import cv2 # type: ignore
import numpy as np # type: ignore
from scipy.interpolate import BSpline # type: ignore
import torch # type: ignore
import torch.nn.functional as F # type: ignore
import torchvision # type: ignore
from ultralytics import YOLO # type: ignore

MODEL = "runs/cvc2_R_mlflow/best.pt"  # .pt, .onnx or .tflite
INPUT_IMAGE = "/datatmp2/joan/aplicacio_llibres/llibres_images/llibres_images_cvc_2_R/llibre2.jpeg"
OUTPUT_IMAGE = "out5.jpg"
YOLO_MODEL = "../App_llibres_claude_modificada_desktop/runs/detect/notebloc/boundingbox_page/weights/best.pt"  # page detector


def load_pt(path):

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    kh, kw = cfg["ctrl_grid"]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if cfg["backbone"].startswith("resnet"):
                r = getattr(torchvision.models, cfg["backbone"])(weights=None)
                self.backbone = torch.nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool,
                                                    r.layer1, r.layer2, r.layer3, r.layer4)
                c = r.fc.in_features
            else:  # mobilenet_v3_large
                self.backbone, c = torchvision.models.mobilenet_v3_large(weights=None).features, 960

            def cbr(cin, cout):
                return torch.nn.Sequential(torch.nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                           torch.nn.BatchNorm2d(cout), torch.nn.ReLU(inplace=True))
            self.grid_head = torch.nn.Sequential(cbr(c, 256), cbr(256, 256), torch.nn.Conv2d(256, 2, 1))
            self.size_head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                                 torch.nn.Linear(c, 128), torch.nn.ReLU(inplace=True),
                                                 torch.nn.Linear(128, 2))
            self.register_buffer("ctrl_identity", torch.zeros(1, 2, kh, kw))  # viene del checkpoint

        def forward(self, x):
            f = self.backbone(x)
            delta = self.grid_head(f)
            if delta.shape[-2:] != (kh, kw):
                delta = F.interpolate(delta, size=(kh, kw), mode="bilinear", align_corners=True)
            return self.ctrl_identity + delta, self.size_head(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net()
    state = {k: v for k, v in ckpt["model"].items() if not k.startswith("decoder.")}
    net.load_state_dict(state)
    net = net.to(device).eval()

    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)  # ImageNet, como en el
    std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)   # .onnx / .tflite

    def run(x):
        with torch.no_grad():
            ctrl, log_size = net(torch.from_numpy((x - mean) / std).to(device))
        return ctrl.cpu().numpy(), log_size.cpu().numpy()
    return run, tuple(cfg["input_size"])


def load_network(path):
    """Input: x float32: (1, 3, H, W) RGB in [0, 1]. Output: (ctrl, log_size): (H, W)."""
    if path.endswith(".pt"):
        return load_pt(path)
    if path.endswith(".onnx"):
        import onnxruntime as ort # type: ignore
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name, shape = sess.get_inputs()[0].name, sess.get_inputs()[0].shape
        outputs = lambda x: sess.run(None, {name: x})  # noqa: E731
    elif path.endswith(".tflite"):
        from ai_edge_litert.interpreter import Interpreter # type: ignore
        runner = Interpreter(model_path=path).get_signature_runner()
        name, details = next(iter(runner.get_input_details().items()))
        shape = details["shape"]
        outputs = lambda x: list(runner(**{name: x}).values())  # noqa: E731
    else:
        raise SystemExit(f"{path}: se esperaba .pt, .onnx o .tflite")

    def run(x):
        outs = outputs(x)  # las salidas se distinguen por su forma
        return next(o for o in outs if o.ndim == 4), next(o for o in outs if o.ndim == 2)
    return run, (int(shape[2]), int(shape[3]))


def crop_page(img_bgr):
    """YOLO page prediction"""
    boxes = YOLO(YOLO_MODEL).predict(img_bgr, imgsz=640, verbose=False)[0].boxes
    if len(boxes) == 0 or boxes.conf.max().item() <= 0.5:
        raise SystemExit("no se ha detectado la página")
    x0, y0, x1, y1 = (int(v) for v in boxes.xyxy[boxes.conf.argmax()].tolist())
    h, w = img_bgr.shape[:2]
    crop = img_bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def make_input(crop, size):
    H, W = size
    h, w = crop.shape[:2]
    img = crop
    quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)  # TL, TR, BR, BL
    shrink = (h - 1) / (H - 1)
    if shrink > 1.5:
        new = (max(1, round(w / shrink)), max(1, round(h / shrink)))
        img = cv2.resize(crop, new, interpolation=cv2.INTER_AREA)
        quad = (quad + 0.5) * np.array([new[0] / w, new[1] / h]) - 0.5
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(dst, quad.astype(np.float32)).astype(np.float64)
    x = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE)
    return (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()


def basis(n_ctrl, n_out):
    """B-spline"""
    knots = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, n_ctrl - 2), [1.0] * 3]
    return BSpline.design_matrix(np.linspace(0.0, 1.0, n_out), knots, 3).toarray().astype(np.float32)


img_bgr = cv2.imread(INPUT_IMAGE, cv2.IMREAD_COLOR)
if img_bgr is None:
    raise SystemExit(f"Could not read {INPUT_IMAGE}.")
crop = crop_page(img_bgr)
h, w = crop.shape[:2]

run, size = load_network(MODEL)
ctrl, log_size = run(make_input(crop, size))
c = ctrl[0].astype(np.float32)                       # (2, Kh, Kw), x e y en [-1, 1] del recorte
out_w = max(2, int(round(np.exp(log_size[0, 0]) * (w - 1))))
out_h = max(2, int(round(np.exp(log_size[0, 1]) * (h - 1))))

bv, bu = basis(c.shape[1], out_h), basis(c.shape[2], out_w)
map_x = bv @ ((c[0] + 1) * (0.5 * (w - 1))) @ bu.T   # px del recorte
map_y = bv @ ((c[1] + 1) * (0.5 * (h - 1))) @ bu.T
out = cv2.remap(crop, map_x, map_y, cv2.INTER_CUBIC, None, cv2.BORDER_REPLICATE)

cv2.imwrite(OUTPUT_IMAGE, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
