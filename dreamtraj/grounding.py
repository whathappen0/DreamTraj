"""Locate the object named in the request: GroundingDINO box -> SAM2 mask -> query points inside the mask."""
import numpy as np
import torch

from . import settings as S


class ObjectLocator:
    def __init__(self, gdino="IDEA-Research/grounding-dino-base", sam2_checkpoint="checkpoints/sam2_hiera_large.pt",
                 sam2_config="configs/sam2/sam2_hiera_l.yaml", device="cuda"):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.device = device
        self.sam = SAM2ImagePredictor(build_sam2(sam2_config, sam2_checkpoint, device=device))
        self.processor = AutoProcessor.from_pretrained(gdino)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(gdino).to(device).eval()

    @torch.no_grad()
    def mask(self, image_rgb, object_name, threshold=S.DETECTION_THRESHOLD):
        """Highest-scoring box for the object name, then its SAM2 mask (bool [H, W]); None if nothing is found."""
        from PIL import Image
        h, w = image_rgb.shape[:2]
        prompt = object_name.strip().lower().rstrip(".") + "."
        inputs = self.processor(images=Image.fromarray(image_rgb), text=prompt, return_tensors="pt").to(self.device)
        res = self.processor.post_process_grounded_object_detection(
            self.detector(**inputs), inputs.input_ids, threshold=threshold, text_threshold=threshold,
            target_sizes=[(h, w)])[0]
        if len(res["boxes"]) == 0:
            return None, None
        j = int(torch.argmax(res["scores"]))
        box = res["boxes"][j].cpu().numpy()
        self.sam.set_image(np.ascontiguousarray(image_rgb))
        masks, _, _ = self.sam.predict(box=box, multimask_output=False)
        return masks[0].astype(bool), float(res["scores"][j])


def query_points(mask, stride=S.QUERY_STRIDE, letterbox=False):
    """Centres of the stride x stride cells of the model-resolution frame that fall inside the mask,
    returned in native pixels [N, 2] (x, y)."""
    nh, nw = mask.shape
    rows, cols = S.HEIGHT // stride, S.WIDTH // stride
    ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    mx, my = (jj.ravel() + 0.5) * stride, (ii.ravel() + 0.5) * stride          # model pixels
    if letterbox:
        s = min(S.WIDTH / nw, S.HEIGHT / nh)
        qx, qy = (mx - (S.WIDTH - nw * s) / 2) / s, (my - (S.HEIGHT - nh * s) / 2) / s
    else:
        qx, qy = mx * (nw / S.WIDTH), my * (nh / S.HEIGHT)
    inside = (qx >= 0) & (qx < nw) & (qy >= 0) & (qy < nh)
    keep = inside.copy()
    keep[inside] = mask[qy[inside].astype(int), qx[inside].astype(int)]
    return np.stack([qx[keep], qy[keep]], 1)
