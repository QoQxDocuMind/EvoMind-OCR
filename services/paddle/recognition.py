"""Selective recovery for the pinned PaddleX 3.8 GenAI client."""

import time
import logging
from statistics import median

LOG = logging.getLogger(__name__)


def separate_leader(row):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    components = sorted(cv2.connectedComponentsWithStats(mask)[2][1:].tolist())
    if not components:
        return None
    height = max(c[3] for c in components)
    groups = []
    for index, (x, y, width, h, _) in enumerate(components):
        if max(width, h) > height * 0.30 or min(width, h) * 2 < max(width, h):
            continue
        if not groups or index != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(index)
    for group in sorted(groups, key=len, reverse=True):
        if len(group) < 3 or group[0] == 0 or group[-1] == len(components) - 1:
            continue
        dots = np.array([components[i] for i in group])
        gaps = np.diff(dots[:, 0])
        if (
            np.ptp(dots[:, 1]) > height * 0.15
            or min(gaps) < height * 0.4
            or max(gaps) > min(gaps) * 1.3
        ):
            continue
        left = max(x + w for x, y, w, h, area in components[: group[0]])
        right = components[group[-1] + 1][0]
        if left >= dots[0, 0] or right <= dots[-1, 0] + dots[-1, 2]:
            continue
        margin = max(1, height // 3)
        first = max(0, components[0][0] - margin)
        return (
            row[:, first : min(left + margin, dots[0, 0])],
            len(group),
            row[:, max(right - margin, dots[-1, 0] + dots[-1, 2]) :],
        )
    return None


def bands(image):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, foreground = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = np.any(foreground != 0, axis=1)
    edges = np.diff(np.r_[False, ink, False].astype(int))
    rows = list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))
    if len(rows) < 2:
        return []
    height = median(end - start for start, end in rows)
    lines = []
    for start, end in rows:
        if lines and start - lines[-1][1] < max(2, height * 0.18):
            lines[-1] = (lines[-1][0], end)
        else:
            lines.append((start, end))
    if len(lines) < 2:
        return []
    cuts = [int((lines[i - 1][1] + lines[i][0]) // 2) for i in range(1, len(lines))]
    return [image[a:b] for a, b in zip([0, *cuts], [*cuts, len(image)])]


def install_recovery(pipeline, owner, threshold):
    """Keep the server finish reason until each region has been validated."""
    rec = pipeline.paddlex_pipeline._pipeline.vl_rec_model
    original = rec._genai_client_process
    detector = {"min_pattern_size": 1, "max_pattern_size": 3, "min_count": threshold}

    def process(data, **params):
        if not any(item["query"] == "OCR:" for item in data):
            return original(data, **params)
        if any(item["query"] != "OCR:" for item in data):
            # Preserve PaddleX ordering when table and OCR tasks share a batch.
            from itertools import groupby

            return [
                text
                for _, group in groupby(data, key=lambda item: item["query"] == "OCR:")
                for text in process(list(group), **params)
            ]
        deadline = (
            owner.deadline or time.monotonic() + owner._config.limits.request_seconds
        )
        pending = []

        def submit(item, encoding):
            ((messages, kwargs),) = rec._doc_vlm_genai_build_request_specs(
                rec.genai_client, [item], encoding, **params
            )
            kwargs["extra_body"]["repetition_detection"] = detector
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Recognition deadline exceeded")
            future = rec.genai_client.create_chat_completion(
                messages, return_future=True, timeout=remaining, **kwargs
            )
            pending.append(future)
            return future

        def choice(future):
            result = future.result(timeout=max(0, deadline - time.monotonic())).choices[
                0
            ]
            if result.finish_reason not in ("stop", "repetition"):
                raise ValueError("Incomplete vLLM recognition")
            return result

        def recover(item):
            retry = choice(submit(item, "PNG"))
            if retry.finish_reason == "stop" and retry.message.content.strip():
                return retry.message.content
            rows = bands(item["image"]) or [item["image"]]
            splits = [separate_leader(row) for row in rows]
            if len(rows) == 1 and not splits[0]:
                raise ValueError("No safe line boundary for recognition retry")
            jobs = []
            for row, split in zip(rows, splits):
                images = (split[0], split[2]) if split else (row,)
                jobs.append(
                    [submit(dict(item, image=image), "PNG") for image in images]
                )
            lines = []
            for split, job in zip(splits, jobs):
                pieces = [choice(task) for task in job]
                if any(
                    p.finish_reason != "stop" or not p.message.content.strip()
                    for p in pieces
                ):
                    raise ValueError("Incomplete line recognition")
                separator = " " + ". " * split[1] if split else ""
                lines.append(separator.join(p.message.content.strip() for p in pieces))
            LOG.info("Recovered %d rows after repetition", len(rows))
            return "\n".join(lines)

        try:
            requests = [submit(item, "JPEG") for item in data]
            results = []
            for item, future in zip(data, requests):
                output = choice(future)
                if output.finish_reason == "repetition":
                    LOG.info("Retrying repeated OCR region with lossless encoding")
                    results.append(recover(item))
                else:
                    results.append(output.message.content)
            return results
        finally:
            for future in pending:
                if not future.done():
                    future.cancel()

    rec._genai_client_process = process
