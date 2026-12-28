"""Extract label-free channel evidence from local encoders and a media manifest."""

import argparse, hashlib, json, subprocess, unicodedata
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import tokenizers
from scipy.special import logsumexp, softmax

cv2.setNumThreads(1)
FFMPEG = "ffmpeg"
ROOT = Path(__file__).resolve().parents[1]
C = spec = json.loads((ROOT / "configs/sensors.json").read_bytes())
shape = json.loads((ROOT / "configs/training.json").read_bytes())["projection"]


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load(name):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(D / name), opt, providers=["CPUExecutionProvider"])


def detector():
    return cv2.FaceDetectorYN.create(
        str(D / "detect.onnx"), "", (320, 320), 0.6, 0.3, 5000
    )


def crops(path, det):
    v = cv2.VideoCapture(str(path))
    count = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    targets = sorted(set(int((count - 1) * p + 0.5) for p in C["frames"]))
    out = []
    many = 0
    try:
        for i in targets:
            v.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, b = v.read()
            if not ok:
                continue
            h, w = b.shape[:2]
            scale = min(1.0, 640 / max(h, w))
            ih, iw = int(h * scale), int(w * scale)
            b = cv2.resize(b, (iw, ih), interpolation=cv2.INTER_AREA)
            det.setInputSize((iw, ih))
            _, faces = det.detect(b)
            if faces is None:
                continue
            if len(faces) > 1:
                many += 1
            box = max(faces, key=lambda x: x[2] * x[3])
            x, y, fw, fh = box[:4]
            size = max(fw, fh) * 1.10
            l = max(0, int(x + fw / 2 - size / 2))
            top = max(0, int(y + fh / 2 - size / 2))
            r = min(iw, int(x + fw / 2 + size / 2))
            bot = min(ih, int(y + fh / 2 + size / 2))
            if r - l < 12 or bot - top < 12:
                continue
            gray = cv2.cvtColor(b[top:bot, l:r], cv2.COLOR_BGR2GRAY)
            out.append(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA))
    finally:
        v.release()
    return out, many


def waveform(path):
    cmd = [
        FFMPEG,
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    z = subprocess.run(cmd, capture_output=True, timeout=25)
    if z.returncode:
        return np.array([], dtype="f")
    return np.frombuffer(z.stdout, dtype="<f4")


def intvar(raw, p):
    v = 0
    d = 0
    while raw[p] >= 128:
        v |= (raw[p] & 127) << d
        d += 7
        p += 1
    return v | (raw[p] << d), p + 1


def fields(raw, a, b):
    while a < b:
        tag, a = intvar(raw, a)
        w = tag & 7
        if w == 0:
            _, e = intvar(raw, a)
        elif w == 1:
            e = a + 8
        elif w == 2:
            l, a = intvar(raw, a)
            e = a + l
        elif w == 5:
            e = a + 4
        else:
            raise ValueError("不支持的消息格式")
        assert e <= b
        yield tag >> 3, a, e
        a = e
    assert a == b


def vint(n):
    v = []
    while n >= 128:
        v.append((n & 127) | 128)
        n >>= 7
    return bytes(v + [n])


def field(k, data):
    return vint((k << 3) + 2) + vint(len(data)) + data


def info(key):
    shape = field(1, field(2, b"obs")) + field(1, b"\x08" + vint(spec["width"]))
    kind = b"\x08\x01" + field(2, shape)
    return field(12, field(1, key.encode()) + field(2, field(1, kind)))


def session():
    f = D / "text.onnx"

    graph = f.read_bytes()
    a, b = next((a, b) for tag, a, b in fields(graph, 0, len(graph)) if tag == 7)
    suffix = b"".join(info(k) for k in spec["nodes"])
    pre = graph[: a - len(vint(b - a))]
    assert pre[-1:] == b"\x3a"
    expanded = b"".join(
        (pre, vint(b - a + len(suffix)), memoryview(graph)[a:b], suffix, graph[b:])
    )
    del graph
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.enable_cpu_mem_arena = False
    engine = ort.InferenceSession(expanded, opt, providers=["CPUExecutionProvider"])

    tok = tokenizers.Tokenizer.from_file(str(D / "tokenizer.json"))
    tok.enable_truncation(max_length=spec["limit"])
    return engine, tok


def extract(engine, tok, text):
    seq = tok.encode(text)
    args = dict(
        input_ids=seq.ids,
        attention_mask=seq.attention_mask,
        token_type_ids=seq.type_ids,
    )
    feed = {
        a.name: np.array(
            [args[a.name]], dtype="int64" if a.type == "tensor(int64)" else "int32"
        )
        for a in engine.get_inputs()
    }
    zs = engine.run(None, feed)
    return zs[0].ravel(), np.stack([x.ravel() for x in zs[1:]])


def face_session(path, key, ort):
    raw = path.read_bytes()
    a, b = next((a, b) for tag, a, b in fields(raw, 0, len(raw)) if tag == 7)
    shape = field(1, field(2, b"obs")) + field(1, field(2, b"latent"))
    kind = b"\x08\x01" + field(2, shape)
    suffix = field(12, field(1, key.encode()) + field(2, field(1, kind)))
    pre = raw[: a - len(vint(b - a))]
    assert pre[-1:] == b"\x3a"
    expanded = b"".join(
        (pre, vint(b - a + len(suffix)), memoryview(raw)[a:b], suffix, raw[b:])
    )
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.enable_cpu_mem_arena = False
    return ort.InferenceSession(expanded, opt, providers=["CPUExecutionProvider"])


def infer(p, text):
    w = waveform(p)
    faces, many = crops(p, det)
    retry = not len(faces)
    if retry:
        faces, many = crops(p, spare)
    limit = C["sample_rate"] * C["longest_seconds"]
    if len(w) > limit:
        start = (len(w) - limit) // 2
        w = w[start : start + limit]
    assert np.isfinite(w).all()

    zt, ht = extract(net, tok, text)
    valid_audio = len(w) >= 3200 and np.any(w)
    lengths = [
        sum(ch.isalnum() for ch in unicodedata.normalize("NFKC", text.lower())),
        len(w) if valid_audio else 0,
        len(faces),
    ]
    native = np.zeros((len(lengths), len(C["vocabulary"])), dtype="d")
    native[0] = zt
    x = np.zeros((len(lengths), shape["width"]), dtype="f")
    x[0, : shape["reading"]] = ht[shape["index"]]
    quality = np.zeros((len(lengths), 3), dtype="d")
    quality[:, 0] = lengths
    quality[2, 1] = many
    for ch, (present, mapping) in enumerate(zip(lengths[1:], C["maps"]), 1):
        if not present:
            continue
        if ch == 1:
            features = audio.run(None, {audio.get_inputs()[0].name: w[None, :]})[0][0]
            vec = np.einsum("ij,j->i", weight, features.mean(0)) + bias
        else:
            items = [
                visual.run(
                    None, {visual.get_inputs()[0].name: f[None, None].astype("f")}
                )
                for f in faces
            ]
            vec = np.stack([a[0][0] for a in items]).mean(0)
            features = np.stack([a[1][0] for a in items])
        native[ch] = vec[mapping]
        quality[ch, -1] = softmax(vec)[
            [i for i in range(len(vec)) if i not in mapping]
        ].sum()
        assert features.shape[1] == shape["widths"][ch]
        x[ch, : features.shape[1] * 2] = np.r_[features.mean(0), features.std(0)]
    assert np.isfinite(x).all() and np.isfinite(native).all()
    return native, quality, x, retry


def setup(assets):
    global D, net, tok, det, spare, audio, visual, weight, bias
    D = Path(assets)
    for name, item in C["files"].items():
        if sha(D / name) != item["sha256"]:
            raise ValueError("感知器校验失败 " + name)
    net, tok = session()
    det = detector()
    spare = cv2.FaceDetectorYN.create(
        str(D / "detect.onnx"),
        "",
        (C["det_size"],) * 2,
        C["spare_score"],
        C["det_nms"],
        C["det_k"],
    )
    audio = load("audio.onnx")
    visual = face_session(D / "face.onnx", C["node"], ort)
    head = json.loads((D / "head.json").read_bytes())
    weight, bias = np.asarray(head["weight"], "f"), np.asarray(head["bias"], "f")


def encode(path, text, groups):
    if not path.is_file() or not text.strip():
        raise ValueError("缺少媒体或文本")
    scores, quality, x, _ = infer(path, text)
    mapped = np.stack([logsumexp(scores[:, g], axis=-1) for g in groups], -1)
    mapped[quality[:, 0] == 0] = 0
    return np.concatenate([mapped, quality, x], -1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "assets", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.protocol.read_bytes())
    groups = [
        [C["vocabulary"].index(v) for v in labels] for labels in cfg["label_sets"]
    ]
    setup(args.assets)
    ids = []
    values = []
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line)
        ids.append(row["id"])
        values.append(encode(args.manifest.parent / row["media"], row["text"], groups))
    if len(set(ids)) != len(ids):
        raise ValueError("样本编号重复")
    with args.output.open("xb") as f:
        np.savez_compressed(f, ids=ids, z=np.stack(values))
