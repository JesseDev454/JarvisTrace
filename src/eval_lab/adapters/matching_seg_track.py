"""Appearance embedding, local feature matching, segmentation, and tracking adapters (Sections 5.6 & 5.7)."""
from __future__ import annotations

import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.eval_lab.interfaces import LocalMatchResult
from src.fine_grained.gpu_manager import release_gpu_memory


class DINOv2AppearanceAdapter:
    """Instance-level appearance embeddings using facebook/dinov2-small (Apache-2.0)."""

    def __init__(
        self,
        repo_id: str = "facebook/dinov2-small",
        revision: str | None = "ed25f3a31f01632728cabb09d1542f84ab7b0056",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = "dinov2-small"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None
        self.embedding_dim = 384

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel
        self._processor = AutoImageProcessor.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = AutoModel.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        ).to(self.device)
        self._model.eval()
        self.embedding_dim = int(self._model.config.hidden_size)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def encode_crops(self, crops: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        self.load()
        if not crops:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(crops), batch_size):
                batch = [im.convert("RGB") for im in crops[i : i + batch_size]]
                inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
                out = self._model(**inputs)
                # Concatenate CLS + mean patch pooling for strong instance + local-detail sensitivity
                cls_tok = out.last_hidden_state[:, 0]
                patch_mean = out.last_hidden_state[:, 1:].mean(dim=1)
                vec = F.normalize(0.5 * F.normalize(cls_tok, dim=-1) + 0.5 * F.normalize(patch_mean, dim=-1), dim=-1)
                chunks.append(vec.cpu().float().numpy())
        return np.vstack(chunks).astype(np.float32)


class OpenCVLocalMatcher:
    """Geometric local feature matcher using OpenCV SIFT or ORB + RANSAC homography."""

    def __init__(self, method: str = "sift", ratio_thresh: float = 0.75, min_inliers: int = 10) -> None:
        self.method = method.lower()
        self.model_id = f"opencv-{self.method}"
        self.ratio_thresh = ratio_thresh
        self.min_inliers = min_inliers
        if self.method == "sift":
            self._det = cv2.SIFT_create(nfeatures=1000)
            self._norm = cv2.NORM_L2
        elif self.method == "orb":
            self._det = cv2.ORB_create(nfeatures=1000)
            self._norm = cv2.NORM_HAMMING
        else:
            raise ValueError(f"Unsupported OpenCV matcher: {method}")
        self._bf = cv2.BFMatcher(self._norm)

    def match(self, img_a_rgb: np.ndarray, img_b_rgb: np.ndarray) -> LocalMatchResult:
        t0 = time.perf_counter()
        ga = cv2.cvtColor(img_a_rgb, cv2.COLOR_RGB2GRAY) if img_a_rgb.ndim == 3 else img_a_rgb
        gb = cv2.cvtColor(img_b_rgb, cv2.COLOR_RGB2GRAY) if img_b_rgb.ndim == 3 else img_b_rgb
        kp1, des1 = self._det.detectAndCompute(ga, None)
        kp2, des2 = self._det.detectAndCompute(gb, None)
        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return LocalMatchResult(
                len(kp1 or []), len(kp2 or []), 0, 0, 0.0, False, 0.0, (time.perf_counter() - t0) * 1000.0, self.model_id
            )
        knn = self._bf.knnMatch(des1, des2, k=2)
        good = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < self.ratio_thresh * pair[1].distance:
                good.append(pair[0])
        inliers = 0
        if len(good) >= 4:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
            if H is not None and mask is not None:
                inliers = int(mask.ravel().sum())
        inlier_ratio = inliers / float(max(1, len(good)))
        verified = inliers >= self.min_inliers and inlier_ratio >= 0.30
        score = min(1.0, (inliers / 40.0) * (0.5 + 0.5 * inlier_ratio))
        return LocalMatchResult(
            num_keypoints_a=len(kp1),
            num_keypoints_b=len(kp2),
            num_matches=len(good),
            num_inliers=inliers,
            inlier_ratio=inlier_ratio,
            geometric_verified=verified,
            score=score,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source_model=self.model_id,
        )


class LightGlueALIKEDMatcher:
    """Learned local feature matcher using ALIKED keypoints + LightGlue + RANSAC geometry."""

    def __init__(self, device: str = "cuda:0", max_keypoints: int = 512, min_inliers: int = 12) -> None:
        self.model_id = "lightglue-aliked"
        self.device = device if torch.cuda.is_available() else "cpu"
        self.max_keypoints = max_keypoints
        self.min_inliers = min_inliers
        self._extractor: Any = None
        self._matcher: Any = None

    def load(self) -> None:
        if self._extractor is not None:
            return
        from lightglue import ALIKED, LightGlue
        self._extractor = ALIKED(max_num_keypoints=self.max_keypoints).eval().to(self.device)
        self._matcher = LightGlue(features="aliked").eval().to(self.device)

    def unload(self) -> None:
        self._extractor = None
        self._matcher = None
        release_gpu_memory()

    def _to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        arr = rgb.astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).to(self.device)

    def match(self, img_a_rgb: np.ndarray, img_b_rgb: np.ndarray) -> LocalMatchResult:
        self.load()
        t0 = time.perf_counter()
        from lightglue.utils import rbd
        with torch.no_grad():
            f0 = self._extractor.extract(self._to_tensor(img_a_rgb))
            f1 = self._extractor.extract(self._to_tensor(img_b_rgb))
            m01 = self._matcher({"image0": f0, "image1": f1})
            f0, f1, m01 = [rbd(x) for x in (f0, f1, m01)]
            kpts0 = f0["keypoints"].detach().cpu().numpy()
            kpts1 = f1["keypoints"].detach().cpu().numpy()
            matches = m01["matches"].detach().cpu().numpy()
        num_m = int(len(matches))
        inliers = 0
        if num_m >= 4:
            p0 = kpts0[matches[:, 0]].astype(np.float32).reshape(-1, 1, 2)
            p1 = kpts1[matches[:, 1]].astype(np.float32).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 5.0)
            if H is not None and mask is not None:
                inliers = int(mask.ravel().sum())
        inlier_ratio = inliers / float(max(1, num_m))
        verified = inliers >= self.min_inliers and inlier_ratio >= 0.35
        score = min(1.0, (inliers / 45.0) * (0.4 + 0.6 * inlier_ratio))
        return LocalMatchResult(
            num_keypoints_a=int(len(kpts0)),
            num_keypoints_b=int(len(kpts1)),
            num_matches=num_m,
            num_inliers=inliers,
            inlier_ratio=inlier_ratio,
            geometric_verified=verified,
            score=score,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source_model=self.model_id,
        )


class SAM2SegmentationAdapter:
    """Box-prompted segmentation using facebook/sam2.1-hiera-tiny (Apache-2.0 via transformers)."""

    def __init__(
        self,
        repo_id: str = "facebook/sam2.1-hiera-tiny",
        revision: str | None = "de431c4043854a71d8101e17995dfe596bf101a5",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = "sam2.1-hiera-tiny"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import Sam2Model, Sam2Processor
        self._processor = Sam2Processor.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = Sam2Model.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        ).to(self.device)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def segment_box(
        self,
        image_rgb: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, float]:
        self.load()
        pil = Image.fromarray(image_rgb).convert("RGB")
        box = [[[float(v) for v in bbox_xyxy]]]
        inputs = self._processor(images=pil, input_boxes=box, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        masks = self._processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )[0]
        scores = outputs.iou_scores.detach().cpu().numpy()[0, 0]
        best_idx = int(np.argmax(scores))
        best_mask = masks[0, best_idx].numpy().astype(bool)
        return best_mask, float(scores[best_idx])
