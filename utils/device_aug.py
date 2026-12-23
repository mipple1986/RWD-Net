"""
设备差异模拟增强（Device-Difference Simulation Augmentation）。

模拟不同眼底相机之间的真实差异：
- 几何：弹性形变、光学畸变、各向异性拉伸、透视畸变
- 光学：暗角、色差、离焦模糊
- 传感：噪声、亮度/Gamma/对比度
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


# ==================== 几何畸变 ====================

def elastic_deform(img, mask, fov, alpha=1.0, sigma=20.0):
    """
    弹性形变：模拟组织/镜头的非线性形变。
    alpha 越大形变越强；sigma 越大形变越平滑。
    """
    H, W = img.shape[:2]
    rng = np.random.RandomState()

    dx = gaussian_filter((rng.rand(H, W) * 2 - 1), sigma) * alpha * W * 0.04
    dy = gaussian_filter((rng.rand(H, W) * 2 - 1), sigma) * alpha * H * 0.04

    x, y = np.meshgrid(np.arange(W), np.arange(H))
    indices = [np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)]

    img_aug = np.stack([
        map_coordinates(img[:, :, c], indices, order=1, mode='reflect')
        for c in range(3)
    ], axis=2).astype(np.uint8)

    mask_aug = map_coordinates(mask.astype(np.float32), indices,
                               order=0, mode='reflect').astype(np.uint8)
    fov_aug = map_coordinates(fov.astype(np.float32), indices,
                              order=0, mode='reflect').astype(np.uint8)
    return img_aug, mask_aug, fov_aug


def optical_distortion(img, mask, fov, k1=0.12):
    """
    光学畸变：模拟不同镜头的桶形/枕形畸变。
    k1 > 0 桶形，k1 < 0 枕形。
    """
    H, W = img.shape[:2]
    camera_matrix = np.array([[W, 0, W / 2],
                              [0, H, H / 2],
                              [0, 0, 1]], dtype=np.float32)
    dist_coeffs = np.array([k1, 0.02, 0, 0], dtype=np.float32)

    new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (W, H), 1, (W, H))
    mapx, mapy = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, new_matrix, (W, H), 5)

    img_aug = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT)
    mask_aug = cv2.remap(mask, mapx, mapy, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_REFLECT)
    fov_aug = cv2.remap(fov, mapx, mapy, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_REFLECT)
    return img_aug, mask_aug, fov_aug


def anisotropic_stretch(img, mask, fov, scale_x=1.0, scale_y=1.08):
    """各向异性拉伸：模拟不同传感器的宽高比差异。"""
    H, W = img.shape[:2]
    M = np.array([[scale_x, 0, 0], [0, scale_y, 0]], dtype=np.float32)

    img_aug = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    mask_aug = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REFLECT)
    fov_aug = cv2.warpAffine(fov, M, (W, H), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_REFLECT)
    return img_aug, mask_aug, fov_aug


def perspective_distort(img, mask, fov, magnitude=0.05):
    """透视畸变：模拟不同拍摄角度。"""
    H, W = img.shape[:2]
    rng = np.random.RandomState()

    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = src + rng.uniform(-magnitude, magnitude, (4, 2)) * np.array([W, H])
    dst = dst.astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)

    img_aug = cv2.warpPerspective(img, M, (W, H),
                                  borderMode=cv2.BORDER_REFLECT)
    mask_aug = cv2.warpPerspective(mask, M, (W, H), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_REFLECT)
    fov_aug = cv2.warpPerspective(fov, M, (W, H), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_REFLECT)
    return img_aug, mask_aug, fov_aug


# ==================== 光照/光学 ====================

def vignetting(img, mask, fov, strength=0.35):
    """暗角：模拟不同照明模式（周边衰减）。"""
    H, W = img.shape[:2]
    y, x = np.ogrid[:H, :W]
    cx, cy = W / 2, H / 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_max = np.sqrt(cx ** 2 + cy ** 2)

    vignette = 1 - strength * (r / r_max) ** 2
    vignette = np.clip(vignette, 0.4, 1.0)[:, :, np.newaxis]

    img_aug = (img.astype(np.float32) * vignette).astype(np.uint8)
    return img_aug, mask, fov


def chromatic_aberration(img, mask, fov, shift=2):
    """色差：模拟镜头色散（红/蓝通道错位）。"""
    H, W = img.shape[:2]
    b, g, r = cv2.split(img)

    M_r = np.float32([[1, 0, shift], [0, 1, 0]])
    M_b = np.float32([[1, 0, -shift], [0, 1, 0]])

    r_shifted = cv2.warpAffine(r, M_r, (W, H),
                               borderMode=cv2.BORDER_REFLECT)
    b_shifted = cv2.warpAffine(b, M_b, (W, H),
                               borderMode=cv2.BORDER_REFLECT)

    img_aug = cv2.merge([b_shifted, g, r_shifted])
    return img_aug, mask, fov


def defocus_blur(img, mask, fov, kernel_size=5):
    """离焦模糊：模拟不同对焦。"""
    img_aug = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
    return img_aug, mask, fov


# ==================== 传感/处理管线 ====================

def brightness_gamma(img, mask, fov, brightness=0.1, gamma=0.9):
    """亮度 + Gamma 变化：模拟不同相机的处理管线。"""
    img_f = img.astype(np.float32) / 255.0
    img_f = np.clip(img_f + brightness, 0, 1)
    img_f = np.power(img_f, gamma)
    img_aug = (img_f * 255).astype(np.uint8)
    return img_aug, mask, fov


def contrast_shift(img, mask, fov, factor=1.15, mean=127.0):
    """对比度变化：模拟不同相机的色调曲线。"""
    img_aug = np.clip((img.astype(np.float32) - mean) * factor + mean,
                      0, 255).astype(np.uint8)
    return img_aug, mask, fov


def sensor_noise(img, mask, fov, sigma=10):
    """传感器噪声。"""
    noise = np.random.normal(0, sigma, img.shape)
    img_aug = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img_aug, mask, fov


# ==================== 设备变体 ====================

def _v_orig(img, mask, fov):
    return img.copy(), mask.copy(), fov.copy()

def _v_flip_h(img, mask, fov):
    return (cv2.flip(img, 1), cv2.flip(mask, 1), cv2.flip(fov, 1))

def _v_flip_v(img, mask, fov):
    return (cv2.flip(img, 0), cv2.flip(mask, 0), cv2.flip(fov, 0))

def _v_rot90(img, mask, fov):
    return (cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(fov, cv2.ROTATE_90_CLOCKWISE))

def _v_dev1_elastic(img, mask, fov):
    """设备1：低端相机 - 弹性形变 + 亮度变化 + 噪声"""
    img, mask, fov = elastic_deform(img, mask, fov, alpha=1.0, sigma=20)
    img, mask, fov = brightness_gamma(img, mask, fov, brightness=0.12, gamma=0.9)
    img, mask, fov = sensor_noise(img, mask, fov, sigma=8)
    return img, mask, fov

def _v_dev2_lens(img, mask, fov):
    """设备2：不同镜头 - 桶形畸变 + 拉伸 + 对比度"""
    img, mask, fov = optical_distortion(img, mask, fov, k1=0.12)
    img, mask, fov = anisotropic_stretch(img, mask, fov, scale_x=1.0, scale_y=1.08)
    img, mask, fov = contrast_shift(img, mask, fov, factor=1.15)
    return img, mask, fov

def _v_dev3_vignette(img, mask, fov):
    """设备3：照明差异 - 暗角 + 亮度/Gamma"""
    img, mask, fov = vignetting(img, mask, fov, strength=0.4)
    img, mask, fov = brightness_gamma(img, mask, fov, brightness=0.15, gamma=0.85)
    return img, mask, fov

def _v_dev4_persp(img, mask, fov):
    """设备4：不同拍摄角度 - 透视 + 色差"""
    img, mask, fov = perspective_distort(img, mask, fov, magnitude=0.05)
    img, mask, fov = chromatic_aberration(img, mask, fov, shift=2)
    return img, mask, fov

def _v_dev5_sensor(img, mask, fov):
    """设备5：不同传感器 - 噪声 + 离焦 + 色温偏移"""
    img, mask, fov = sensor_noise(img, mask, fov, sigma=12)
    img, mask, fov = defocus_blur(img, mask, fov, kernel_size=5)
    img, mask, fov = brightness_gamma(img, mask, fov, brightness=-0.05, gamma=1.15)
    return img, mask, fov

def _v_dev6_elastic_lens(img, mask, fov):
    """设备6：弹性 + 枕形畸变"""
    img, mask, fov = elastic_deform(img, mask, fov, alpha=1.4, sigma=25)
    img, mask, fov = optical_distortion(img, mask, fov, k1=-0.08)
    return img, mask, fov

def _v_dev7_mixed(img, mask, fov):
    """设备7：重度混合 - 弹性 + 畸变 + 暗角 + 色差 + 噪声"""
    img, mask, fov = elastic_deform(img, mask, fov, alpha=1.2, sigma=22)
    img, mask, fov = optical_distortion(img, mask, fov, k1=0.1)
    img, mask, fov = vignetting(img, mask, fov, strength=0.35)
    img, mask, fov = chromatic_aberration(img, mask, fov, shift=2)
    img, mask, fov = brightness_gamma(img, mask, fov, brightness=0.05, gamma=0.95)
    img, mask, fov = sensor_noise(img, mask, fov, sigma=6)
    return img, mask, fov


DEVICE_VARIANTS = {
    "orig":           _v_orig,
    "flip_h":         _v_flip_h,
    "flip_v":         _v_flip_v,
    "rot90":          _v_rot90,
    "dev1_elastic":   _v_dev1_elastic,
    "dev2_lens":      _v_dev2_lens,
    "dev3_vignette":  _v_dev3_vignette,
    "dev4_persp":     _v_dev4_persp,
    "dev5_sensor":    _v_dev5_sensor,
    "dev6_elastic_lens": _v_dev6_elastic_lens,
    "dev7_mixed":     _v_dev7_mixed,
}