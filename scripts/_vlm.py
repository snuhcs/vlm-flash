"""LLaVA-OneVision helpers shared by run.py and reorder.py.

None of this is part of the library. It is the model-specific half that turns
a clip into per-frame token chunks, which is what lets one mask be chosen per
frame rather than once for the whole video.
"""

from __future__ import annotations

import torch

import vlmflash

PROMPT = "Describe what happens in this video."


def load_frames(path: str | None, count: int, size: int = 384):
    """Frames from a video file, or a synthetic clip when no file is given.

    The paper samples frames uniformly over the whole clip, which is what
    linspace does here.
    """
    from PIL import Image

    if path is None:
        # A minimal fallback for argument-free runs. Use make_clip.py or a
        # representative video when deriving a reorder map.
        frames = []
        for i in range(count):
            a = torch.full((size, size, 3), 32, dtype=torch.uint8)
            x = int(i / max(count - 1, 1) * (size - 96))
            a[size // 3 : size // 3 + 96, x : x + 96] = 220
            frames.append(Image.fromarray(a.numpy()))
        return frames, True

    import cv2

    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or count
    picks = {int(i) for i in torch.linspace(0, total - 1, count).tolist()}
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in picks:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        i += 1
    cap.release()
    if not frames:
        raise SystemExit(f"no frames decoded from {path}")
    return frames, False


def load_model(name: str, device: str):
    """The model and its processor, in fp16, ready to run."""
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    processor = AutoProcessor.from_pretrained(name)
    try:
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            name, dtype=torch.float16)
    except TypeError:
        # transformers renamed torch_dtype to dtype during the 4.5x series.
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.float16)
    return model.to(device).eval(), processor


def encode_video(model, processor, frames, device) -> torch.Tensor:
    """Frames to language-model tokens, as a flat [tokens, hidden] tensor.

    Splitting the vision tower from the language model this way is what lets
    the mask be chosen per frame chunk rather than once per prompt.
    """
    with torch.no_grad():
        pixels = processor.video_processor(
            videos=[frames], return_tensors="pt")["pixel_values_videos"].to(device, torch.float16)
        # Older transformers does not read these off the config for you.
        tokens = model.get_video_features(
            pixels,
            vision_feature_layer=model.config.vision_feature_layer,
            vision_feature_select_strategy=model.config.vision_feature_select_strategy,
        )
    # Newer transformers hands back the vision tower's output object with the
    # projected features on pooler_output. Older ones hand back the tensor.
    tokens = getattr(tokens, "pooler_output", tokens)
    if isinstance(tokens, (list, tuple)):
        tokens = torch.cat([t.reshape(-1, t.shape[-1]) for t in tokens])
    return tokens.reshape(-1, tokens.shape[-1])


def append_frames(model, video_tokens, chunk_tokens, device, sparsify=False, prompt_ids=None,
                  after_chunks=None):
    """Feed the video one chunk of frame tokens at a time.

    Returns the next-token logits when ``prompt_ids`` is given, the records
    collected while sparsifying, and the microseconds spent reading.

    Passing ``inputs_embeds`` without pixel values skips the vision tower and
    runs the language model, so this needs no access to the model internals.
    """
    import transformers

    cache = transformers.DynamicCache()
    records, io_us, offset = [], 0.0, 0

    def feed_frames(embeds):
        """Append visual tokens without computing discarded vocabulary logits.

        The paper's frame-appending stage only needs the updated KV cache.
        Calling the VLM wrapper here also runs ``lm_head`` and, in flash mode,
        needlessly multiplies by that large matrix once per frame.
        """
        nonlocal offset
        position = torch.arange(offset, offset + embeds.shape[1], device=device)
        out = model.language_model(inputs_embeds=embeds, past_key_values=cache,
                                   use_cache=True, cache_position=position)
        offset += embeds.shape[1]
        return out

    def feed_logits(embeds):
        nonlocal offset
        position = torch.arange(offset, offset + embeds.shape[1], device=device)
        out = model(inputs_embeds=embeds, past_key_values=cache,
                    use_cache=True, cache_position=position)
        offset += embeds.shape[1]
        return out.logits

    with torch.no_grad():
        for start in range(0, video_tokens.shape[0], chunk_tokens):
            chunk = video_tokens[start : start + chunk_tokens].unsqueeze(0).to(torch.float16)
            if not sparsify:
                feed_frames(chunk)
                continue
            # Only the frame-appending forwards are sparsified.
            with vlmflash.enabled(collect=True) as chunk_records:
                feed_frames(chunk)
            records.extend(chunk_records)
            io_us += sum(r.io_us for r in chunk_records if r.io_us is not None)
        if after_chunks is not None:
            after_chunks()
        logits = None
        if prompt_ids is not None:
            # The prompt and the answer stay dense, as in the paper.
            logits = feed_logits(model.get_input_embeddings()(prompt_ids))[:, -1].float()
    return logits, records, io_us


def contiguity_summary(masks) -> tuple[float, int, dict[int, int]]:
    """Average run length, total run count and aggregate run histogram."""
    total_rows, total_runs = 0, 0
    histogram: dict[int, int] = {}
    for mask in masks:
        for length, count in vlmflash.LatencyTable.contiguity_histogram(mask).items():
            total_rows += length * count
            total_runs += count
            histogram[length] = histogram.get(length, 0) + count
    return (total_rows / total_runs if total_runs else 0.0), total_runs, histogram


class _Capturing:
    """Passes a policy through while keeping the mask it produced."""

    def __init__(self, inner, sink):
        self.inner, self.sink = inner, sink
        # SparseLinear prices a projection left dense with the policy's table.
        self.table = getattr(inner, "table", None)

    def __call__(self, *args, **kwargs):
        selection = self.inner(*args, **kwargs)
        self.sink.append(selection.mask.detach().cpu())
        return selection


def capturing_masks(model, handle):
    """Context manager that swaps in mask-keeping policies for the duration.

    A Record carries statistics rather than the mask itself, so wrap each
    policy to keep a copy on the way through. A projection with sparsity 0 never
    calls its policy, so it leaves no mask here.
    """
    import contextlib

    @contextlib.contextmanager
    def _cm():
        masks: list[torch.Tensor] = []
        originals = {}
        for name in handle.names:
            module = model.get_submodule(name)
            originals[name] = module.nc_policy
            module.nc_policy = _Capturing(module.nc_policy, masks)
        try:
            yield masks
        finally:
            for name, policy in originals.items():
                model.get_submodule(name).nc_policy = policy

    return _cm()
