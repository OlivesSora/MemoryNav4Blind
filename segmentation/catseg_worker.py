"""Persistent Mapillary walkable-mask service for online navigation.

Run this module in an environment with Transformers and TensorRT available.
It loads the Mapillary Mask2Former 224x224 engine once and serves BGR frames
over a Unix domain socket, returning a full-frame walkable mask. The online
provider owns the process and communicates with it via
:mod:`memory_nav.segmentation.protocol`.

Example::

    ~/anaconda3/envs/catseg/bin/python -m memory_nav.segmentation.catseg_worker \
        --socket /tmp/memory_nav_mapillary.sock

Inference crops the bottom-centered 224/384 portion of each source frame and
resizes it to the fixed engine input. Pixels outside the crop are non-walkable.
"""

from __future__ import annotations

import argparse
import signal
import socket
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ENGINE = Path(
    "/home/wheeltec/projects/xzd/vistas_tensorrt/vistas_mask2former_224_fp16.engine"
)
DEFAULT_FALLBACK_ENGINE = Path(
    "/home/wheeltec/projects/xzd/vistas_tensorrt/vistas_mask2former_384_fp16.engine"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, help="Unix domain socket path")
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--fallback-engine", type=Path, default=DEFAULT_FALLBACK_ENGINE)
    parser.add_argument("--confidence-threshold", type=float, default=0.293)
    parser.add_argument(
        "--model-id", default="facebook/mask2former-swin-large-mapillary-vistas-semantic"
    )
    parser.add_argument(
        "--input-scale",
        type=float,
        default=1.0,
        help="Downscale frames before inference (0 < scale <= 1)",
    )
    parser.add_argument(
        "--trt-python-path", default="/usr/lib/python3.10/dist-packages"
    )
    parser.add_argument("--warmup", type=int, default=1)
    # Keep the former worker CLI parseable for existing launch scripts.
    parser.add_argument("--backend", choices=("pytorch", "tensorrt", "mapillary"), default="mapillary")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--min-size-test", type=int, default=None)
    parser.add_argument("--trt-warmup", type=int, default=None)
    parser.add_argument("--catseg-dir")
    parser.add_argument("--config")
    parser.add_argument("--weights")
    parser.add_argument("--walkable-names")
    parser.add_argument("--trt-clip-engine")
    parser.add_argument("--trt-aggregator-engine")
    return parser.parse_args(argv)


def _serve_connection(
    connection, infer_mask, default_scale: float, allow_input_scale: bool = True,
    valid_mask_fn=None,
) -> None:
    from memory_nav.segmentation.protocol import recv_message, send_message

    while True:
        try:
            message = recv_message(connection)
        except (ConnectionError, OSError, ValueError):
            return
        if message is None or message.get("type") == "shutdown":
            return
        if message.get("type") != "frame":
            send_message(connection, {"type": "error", "error": f"unknown request: {message.get('type')}"})
            continue
        image = message.get("image")
        if image is None or not isinstance(image, np.ndarray):
            send_message(connection, {"type": "error", "error": "missing frame"})
            continue
        requested_scale = float(message.get("scale", default_scale))
        frame_id = str(message.get("frame_id", ""))
        captured_at_s = message.get("captured_at_s")
        scale = requested_scale if allow_input_scale else 1.0
        started = time.perf_counter()
        try:
            processed = image
            if 0.0 < scale < 1.0:
                processed = cv2.resize(
                    image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
            mask = infer_mask(processed)
            valid_mask = (
                valid_mask_fn(image.shape)
                if valid_mask_fn is not None
                else np.ones(image.shape[:2], dtype=bool)
            )
            if mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            send_message(
                connection,
                {
                    "type": "mask",
                    "frame_id": frame_id,
                    "captured_at_s": captured_at_s,
                    "mask": mask.astype(np.uint8) * 255,
                    "valid_mask": valid_mask.astype(np.uint8) * 255,
                    "confidence": getattr(getattr(infer_mask, "__self__", None), "last_confidence", None),
                    "fallback_used": getattr(getattr(infer_mask, "__self__", None), "last_fallback_used", False),
                    "elapsed_s": time.perf_counter() - started,
                    "scale": scale,
                },
            )
        except Exception as exc:  # Keep the service alive across per-frame errors.
            send_message(connection, {"type": "error", "error": str(exc)})


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    socket_path = Path(args.socket).expanduser()
    if socket_path.exists():
        socket_path.unlink()

    from memory_nav.segmentation.mapillary_trt import MapillaryTensorRTPredictor

    predictor = MapillaryTensorRTPredictor(
        engine_path=args.engine,
        fallback_engine_path=args.fallback_engine,
        model_id=args.model_id,
        tensorrt_python_path=args.trt_python_path,
        warmup=args.warmup,
        confidence_threshold=args.confidence_threshold,
    )
    infer_mask = predictor.predict
    valid_mask_fn = predictor.valid_mask
    close_predictor = predictor.close
    allow_input_scale = False

    print(
        f"[mapillary-worker] input=224x224 fallback=384x384 confidence_threshold={predictor.confidence_threshold:.3f} walkable_ids={predictor.walkable_ids}",
        flush=True,
    )
    print(f"[mapillary-worker] ready on {socket_path}", flush=True)

    stop = {"flag": False}

    def _handle_signal(*_args) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(socket_path))
        server.listen(1)
        server.settimeout(0.5)
        while not stop["flag"]:
            try:
                connection, _address = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with connection:
                _serve_connection(
                    connection,
                    infer_mask,
                    args.input_scale,
                    allow_input_scale=allow_input_scale,
                    valid_mask_fn=valid_mask_fn,
                )
    finally:
        server.close()
        if close_predictor is not None:
            close_predictor()
        try:
            socket_path.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
