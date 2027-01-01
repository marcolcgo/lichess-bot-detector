"""Convert CSSLab Maia Leela Chess Zero (.pb.gz) weights into ONNX (.onnx) models
compatible with `onnxruntime` and `src.v25_features.MaiaDivergenceScorer`.

Uses only standard library + numpy (no `onnx`, `torch`, or `lc0` binary required)
by serializing a standard ONNX IR v7 / opset 13 protobuf graph directly.

Verified architecture of CSSLab Maia v1.0 (`maia-{1100,1300,1500,1700,1900}.pb.gz`):
- Input: `(N, 112, 8, 8)` float32 classical Lc0 planes
- Stem: Conv2d(112 -> 64, 3x3, pad=1) + fused BatchNorm + ReLU
- Tower: 6 SE-ResNet blocks (Conv3x3+BN+ReLU -> Conv3x3+BN -> SE(64->8->128) -> Add -> ReLU)
- Policy head (POLICY_CONVOLUTION):
    Conv2d(64 -> 64, 3x3, pad=1) + fused BN + ReLU
    -> Conv2d(64 -> 80, 3x3, pad=1, bias)
    -> Reshape(N, 5120) -> Gather(axis=1, indices=1858-move map) -> `(N, 1858)` policy logits
"""

from __future__ import annotations

import gzip
from pathlib import Path
import struct
import sys
from typing import Any

import chess
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.v25_features import _build_lc0_policy_index_map  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal Protobuf wire reader (for Lc0 Net .pb.gz) & writer (for ONNX .onnx)
# ---------------------------------------------------------------------------


def _parse_pb(data: bytes) -> list[tuple[int, int, Any]]:
    """Decode top-level protobuf fields as `(field_number, wire_type, value)`."""
    i = 0
    n = len(data)
    out: list[tuple[int, int, Any]] = []
    while i < n:
        tag = 0
        shift = 0
        while True:
            b = data[i]
            i += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            val = 0
            shift = 0
            while True:
                b = data[i]
                i += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            out.append((fn, wt, val))
        elif wt == 2:
            length = 0
            shift = 0
            while True:
                b = data[i]
                i += 1
                length |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            out.append((fn, wt, data[i : i + length]))
            i += length
        elif wt == 5:
            out.append((fn, wt, struct.unpack("<f", data[i : i + 4])[0]))
            i += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt} at field {fn}")
    return out


def _decode_linear16_layer(raw: bytes) -> np.ndarray:
    """Decode an Lc0 `Weights.Layer` LINEAR16 quantized parameter array to float32."""
    d = {fn: val for fn, _, val in _parse_pb(raw)}
    min_v = float(d[1])
    max_v = float(d[2])
    arr = np.frombuffer(d[3], dtype=np.uint16).astype(np.float32)
    return min_v + (max_v - min_v) * (arr / 65535.0)


def _varint(v: int) -> bytes:
    """Encode a signed/unsigned integer as protobuf varint (int64 two's complement for negatives)."""
    if v < 0:
        v += 1 << 64
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_varint(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _pb_bytes(field_num: int, val: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(val)) + val


def _pb_str(field_num: int, val: str) -> bytes:
    return _pb_bytes(field_num, val.encode("utf-8"))


# ---------------------------------------------------------------------------
# ONNX Protobuf helpers (IR version 7, opset 13)
# ---------------------------------------------------------------------------

ONNX_FLOAT = 1
ONNX_INT64 = 7


def _onnx_tensor(name: str, arr: np.ndarray) -> bytes:
    """Serialize a numpy array as an ONNX `TensorProto` using `raw_data`."""
    if arr.dtype == np.float32:
        dtype_code = ONNX_FLOAT
    elif arr.dtype == np.int64:
        dtype_code = ONNX_INT64
    else:
        raise TypeError(f"Unsupported ONNX tensor dtype: {arr.dtype}")

    buf = bytearray()
    for dim in arr.shape:
        buf += _pb_varint(1, int(dim))  # dims
    buf += _pb_varint(2, dtype_code)  # data_type
    buf += _pb_str(8, name)  # name
    buf += _pb_bytes(9, np.ascontiguousarray(arr).tobytes())  # raw_data
    return bytes(buf)


def _onnx_attr_int(name: str, val: int) -> bytes:
    return _pb_str(1, name) + _pb_varint(3, val) + _pb_varint(20, 2)  # type=INT(2)


def _onnx_attr_ints(name: str, vals: list[int]) -> bytes:
    buf = bytearray(_pb_str(1, name))
    for v in vals:
        buf += _pb_varint(8, v)  # ints (field 8 in ONNX AttributeProto)
    buf += _pb_varint(20, 7)  # type=INTS(7)
    return bytes(buf)


def _onnx_node(
    op_type: str,
    inputs: list[str],
    outputs: list[str],
    name: str,
    attrs: list[bytes] | None = None,
) -> bytes:
    buf = bytearray()
    for inp in inputs:
        buf += _pb_str(1, inp)
    for out in outputs:
        buf += _pb_str(2, out)
    buf += _pb_str(3, name)
    buf += _pb_str(4, op_type)
    if attrs:
        for a in attrs:
            buf += _pb_bytes(5, a)
    return bytes(buf)


def _onnx_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    shape_buf = bytearray()
    for d in dims:
        if isinstance(d, int):
            dim_msg = _pb_varint(1, d)  # dim_value
        else:
            dim_msg = _pb_str(2, d)  # dim_param
        shape_buf += _pb_bytes(1, dim_msg)  # dim
    tensor_type = _pb_varint(1, elem_type) + _pb_bytes(2, bytes(shape_buf))
    type_proto = _pb_bytes(1, tensor_type)  # tensor_type
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


# ---------------------------------------------------------------------------
# Lc0 Convolutional Policy (80x8x8 -> 1858) gather index table
# ---------------------------------------------------------------------------


def build_conv_policy_gather_indices() -> np.ndarray:
    """Build the 1,858-element int64 index table mapping flat `(80, 8, 8)` -> `_LC0_POLICY_INDEX`.

    Lc0 convolutional policy planes (80 total, 0..72 active, 73..79 unused padding):
    - Planes  0..55: 8 queen directions (N, NE, E, SE, S, SW, W, NW) x 7 distances (1..7)
    - Planes 56..63: 8 knight jumps clockwise from (+1, +2)
    - Planes 64..72: 9 underpromotions from rank 6 -> rank 7:
                     3 piece types (knight, bishop, rook) x 3 directions (-1, 0, +1)
    """
    policy_index = _build_lc0_policy_index_map()
    gather_idx = np.full(1858, -1, dtype=np.int64)

    # 1) Queen-like moves: 8 directions x 7 distances.
    queen_dirs = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    for d_idx, (df, dr) in enumerate(queen_dirs):
        for dist in range(1, 8):
            plane = d_idx * 7 + (dist - 1)
            for r0 in range(8):
                for f0 in range(8):
                    f1, r1 = f0 + df * dist, r0 + dr * dist
                    if 0 <= f1 < 8 and 0 <= r1 < 8:
                        uci = chess.Move(chess.square(f0, r0), chess.square(f1, r1)).uci()
                        flat_pos = plane * 64 + r0 * 8 + f0
                        gather_idx[policy_index[uci]] = flat_pos

    # 2) Knight moves: 8 jumps clockwise from NNE (+1, +2).
    knight_dirs = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
    for k_idx, (df, dr) in enumerate(knight_dirs):
        plane = 56 + k_idx
        for r0 in range(8):
            for f0 in range(8):
                f1, r1 = f0 + df, r0 + dr
                if 0 <= f1 < 8 and 0 <= r1 < 8:
                    uci = chess.Move(chess.square(f0, r0), chess.square(f1, r1)).uci()
                    flat_pos = plane * 64 + r0 * 8 + f0
                    gather_idx[policy_index[uci]] = flat_pos

    # 3) Underpromotions: rank 6 -> rank 7.
    # Lc0 conv policy order: planes 64..66 = left (-1) N/B/R, 67..69 = straight (0) N/B/R, 70..72 = right (+1) N/B/R.
    promo_dirs = (-1, 0, 1)
    promo_chars = ("n", "b", "r")
    for p_dir_idx, df in enumerate(promo_dirs):
        for p_ch_idx, p_ch in enumerate(promo_chars):
            plane = 64 + p_dir_idx * 3 + p_ch_idx
            for f0 in range(8):
                f1 = f0 + df
                if 0 <= f1 < 8:
                    uci = chess.Move(chess.square(f0, 6), chess.square(f1, 7)).uci() + p_ch
                    flat_pos = plane * 64 + 6 * 8 + f0
                    gather_idx[policy_index[uci]] = flat_pos

    if (gather_idx < 0).any():
        missing = int((gather_idx < 0).sum())
        raise RuntimeError(f"Conv policy gather map is missing {missing} entries.")
    return gather_idx


# ---------------------------------------------------------------------------
# Fused Conv+BN extraction & ONNX graph assembly
# ---------------------------------------------------------------------------


def _extract_fused_conv3x3(
    block_raw: bytes,
    in_c: int,
    out_c: int,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Conv3x3 weights + biases, folding BatchNorm analytically for fast CPU inference."""
    d = {fn: val for fn, _, val in _parse_pb(block_raw)}
    w = _decode_linear16_layer(d[1]).reshape(out_c, in_c, 3, 3).astype(np.float32)
    b = _decode_linear16_layer(d[2]).astype(np.float32) if 2 in d else np.zeros(out_c, dtype=np.float32)

    if 3 in d:
        mean = _decode_linear16_layer(d[3]).astype(np.float32)
        var = _decode_linear16_layer(d[4]).astype(np.float32)
        gamma = _decode_linear16_layer(d[5]).astype(np.float32)
        beta = _decode_linear16_layer(d[6]).astype(np.float32)
        scale = gamma / np.sqrt(var + eps)
        w = w * scale.reshape(out_c, 1, 1, 1)
        b = (b - mean) * scale + beta

    return w.astype(np.float32), b.astype(np.float32)


def convert_maia_pb_to_onnx(pb_gz_path: Path, onnx_path: Path) -> Path:
    """Convert one Maia `.pb.gz` weight file into an ONNX policy network."""
    raw = gzip.open(pb_gz_path, "rb").read()
    top = dict((fn, val) for fn, _, val in _parse_pb(raw))
    wf = _parse_pb(top[10])

    inp_raw = [v for f, _, v in wf if f == 1][0]
    res_raws = [v for f, _, v in wf if f == 2]
    pol1_raw = [v for f, _, v in wf if f == 11][0]
    pol_raw = [v for f, _, v in wf if f == 3][0]

    # Infer channel width from input conv weights (out_c * 112 * 9).
    inp_d = {fn: val for fn, _, val in _parse_pb(inp_raw)}
    n_inp_params = len(_decode_linear16_layer(inp_d[1]))
    filters = n_inp_params // (112 * 9)

    nodes: list[bytes] = []
    initializers: list[bytes] = []

    def add_init(name: str, arr: np.ndarray) -> None:
        initializers.append(_onnx_tensor(name, arr))

    conv3x3_attrs = [
        _onnx_attr_ints("kernel_shape", [3, 3]),
        _onnx_attr_ints("pads", [1, 1, 1, 1]),
    ]

    # 1) Input stem: Conv3x3(112 -> filters) + ReLU
    w_in, b_in = _extract_fused_conv3x3(inp_raw, 112, filters)
    add_init("input_w", w_in)
    add_init("input_b", b_in)
    nodes.append(_onnx_node("Conv", ["input_planes", "input_w", "input_b"], ["stem_conv"], "stem_conv", conv3x3_attrs))
    nodes.append(_onnx_node("Relu", ["stem_conv"], ["h0"], "stem_relu"))

    # 2) Residual SE tower
    prev = "h0"
    add_init("se_flat_shape", np.array([-1, filters], dtype=np.int64))
    add_init("se_4d_shape", np.array([-1, filters, 1, 1], dtype=np.int64))
    add_init("se_split_sizes", np.array([filters, filters], dtype=np.int64))

    for idx, rb in enumerate(res_raws):
        rd = {fn: val for fn, _, val in _parse_pb(rb)}
        w1, b1 = _extract_fused_conv3x3(rd[1], filters, filters)
        w2, b2 = _extract_fused_conv3x3(rd[2], filters, filters)
        add_init(f"r{idx}_c1_w", w1)
        add_init(f"r{idx}_c1_b", b1)
        add_init(f"r{idx}_c2_w", w2)
        add_init(f"r{idx}_c2_b", b2)

        nodes.append(_onnx_node("Conv", [prev, f"r{idx}_c1_w", f"r{idx}_c1_b"], [f"r{idx}_c1"], f"r{idx}_c1", conv3x3_attrs))
        nodes.append(_onnx_node("Relu", [f"r{idx}_c1"], [f"r{idx}_r1"], f"r{idx}_r1"))
        nodes.append(_onnx_node("Conv", [f"r{idx}_r1", f"r{idx}_c2_w", f"r{idx}_c2_b"], [f"r{idx}_c2"], f"r{idx}_c2", conv3x3_attrs))

        # Squeeze-and-Excitation block
        se_d = {fn: val for fn, _, val in _parse_pb(rd[3])}
        se_b1 = _decode_linear16_layer(se_d[2]).astype(np.float32)
        se_c = len(se_b1)
        se_w1 = _decode_linear16_layer(se_d[1]).reshape(se_c, filters).T.astype(np.float32)  # (filters, se_c)
        se_w2 = _decode_linear16_layer(se_d[3]).reshape(2 * filters, se_c).T.astype(np.float32)  # (se_c, 2*filters)
        se_b2 = _decode_linear16_layer(se_d[4]).astype(np.float32)

        add_init(f"r{idx}_se_w1", se_w1)
        add_init(f"r{idx}_se_b1", se_b1)
        add_init(f"r{idx}_se_w2", se_w2)
        add_init(f"r{idx}_se_b2", se_b2)

        nodes.append(_onnx_node("GlobalAveragePool", [f"r{idx}_c2"], [f"r{idx}_gap"], f"r{idx}_gap"))
        nodes.append(_onnx_node("Reshape", [f"r{idx}_gap", "se_flat_shape"], [f"r{idx}_gap_flat"], f"r{idx}_gap_flat"))
        nodes.append(_onnx_node("Gemm", [f"r{idx}_gap_flat", f"r{idx}_se_w1", f"r{idx}_se_b1"], [f"r{idx}_fc1"], f"r{idx}_fc1"))
        nodes.append(_onnx_node("Relu", [f"r{idx}_fc1"], [f"r{idx}_fc1_r"], f"r{idx}_fc1_r"))
        nodes.append(_onnx_node("Gemm", [f"r{idx}_fc1_r", f"r{idx}_se_w2", f"r{idx}_se_b2"], [f"r{idx}_fc2"], f"r{idx}_fc2"))
        nodes.append(
            _onnx_node(
                "Split",
                [f"r{idx}_fc2", "se_split_sizes"],
                [f"r{idx}_gam_raw", f"r{idx}_bet_raw"],
                f"r{idx}_split",
                [_onnx_attr_int("axis", 1)],
            )
        )
        nodes.append(_onnx_node("Sigmoid", [f"r{idx}_gam_raw"], [f"r{idx}_gam_sig"], f"r{idx}_sig"))
        nodes.append(_onnx_node("Reshape", [f"r{idx}_gam_sig", "se_4d_shape"], [f"r{idx}_gam"], f"r{idx}_gam_r"))
        nodes.append(_onnx_node("Reshape", [f"r{idx}_bet_raw", "se_4d_shape"], [f"r{idx}_bet"], f"r{idx}_bet_r"))
        nodes.append(_onnx_node("Mul", [f"r{idx}_c2", f"r{idx}_gam"], [f"r{idx}_scaled"], f"r{idx}_mul"))
        nodes.append(_onnx_node("Add", [f"r{idx}_scaled", f"r{idx}_bet"], [f"r{idx}_se_out"], f"r{idx}_se_add"))
        nodes.append(_onnx_node("Add", [prev, f"r{idx}_se_out"], [f"r{idx}_res"], f"r{idx}_res_add"))
        out_name = f"h{idx + 1}"
        nodes.append(_onnx_node("Relu", [f"r{idx}_res"], [out_name], f"r{idx}_relu"))
        prev = out_name

    # 3) Convolutional policy head: Conv3x3(64 -> 64)+ReLU -> Conv3x3(64 -> 80) -> Gather 1858
    wp1, bp1 = _extract_fused_conv3x3(pol1_raw, filters, filters)
    wp2, bp2 = _extract_fused_conv3x3(pol_raw, filters, 80)
    add_init("pol1_w", wp1)
    add_init("pol1_b", bp1)
    add_init("pol2_w", wp2)
    add_init("pol2_b", bp2)
    add_init("pol_flat_shape", np.array([-1, 80 * 8 * 8], dtype=np.int64))
    add_init("pol_gather_idx", build_conv_policy_gather_indices())

    nodes.append(_onnx_node("Conv", [prev, "pol1_w", "pol1_b"], ["pol1_c"], "pol1_c", conv3x3_attrs))
    nodes.append(_onnx_node("Relu", ["pol1_c"], ["pol1_r"], "pol1_r"))
    nodes.append(_onnx_node("Conv", ["pol1_r", "pol2_w", "pol2_b"], ["pol2_c"], "pol2_c", conv3x3_attrs))
    nodes.append(_onnx_node("Reshape", ["pol2_c", "pol_flat_shape"], ["pol_flat"], "pol_flat"))
    nodes.append(
        _onnx_node(
            "Gather",
            ["pol_flat", "pol_gather_idx"],
            ["policy_logits"],
            "pol_gather",
            [_onnx_attr_int("axis", 1)],
        )
    )

    # Assemble GraphProto and ModelProto
    graph_buf = bytearray()
    for nd in nodes:
        graph_buf += _pb_bytes(1, nd)  # node
    graph_buf += _pb_str(2, pb_gz_path.stem)  # name
    for init in initializers:
        graph_buf += _pb_bytes(5, init)  # initializer
    graph_buf += _pb_bytes(11, _onnx_value_info("input_planes", ONNX_FLOAT, ["batch", 112, 8, 8]))  # input
    graph_buf += _pb_bytes(12, _onnx_value_info("policy_logits", ONNX_FLOAT, ["batch", 1858]))  # output

    opset_import = _pb_str(1, "") + _pb_varint(2, 13)  # default domain, opset 13
    model_buf = bytearray()
    model_buf += _pb_varint(1, 7)  # ir_version = 7
    model_buf += _pb_str(2, "chess-ml-maia-converter")  # producer_name
    model_buf += _pb_bytes(7, bytes(graph_buf))  # graph
    model_buf += _pb_bytes(8, opset_import)  # opset_import

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(bytes(model_buf))
    return onnx_path


def main() -> None:
    maia_dir = REPO_ROOT / "models" / "maia"
    pb_files = sorted(maia_dir.glob("maia-*.pb.gz"))
    if not pb_files:
        print(f"No maia-*.pb.gz files found in {maia_dir}")
        sys.exit(1)

    for pb_file in pb_files:
        stem = pb_file.name.replace(".pb.gz", "")
        out_onnx = maia_dir / f"{stem}.onnx"
        convert_maia_pb_to_onnx(pb_file, out_onnx)
        print(f"[ok] {pb_file.name} -> {out_onnx.name} ({out_onnx.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
