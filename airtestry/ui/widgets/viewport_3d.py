"""Native GPU-accelerated OpenGL 3D viewport widget for meshes and point clouds."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QMouseEvent,
    QPainter,
    QPen,
    QSurfaceFormat,
    QWheelEvent,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from airtestry.core.paths import HDRIS_DIR
from airtestry.ui.widgets.hdri_loader import (
    BUILTIN_HDRI_PRESETS,
    list_user_hdris,
    load_hdri_rgb32,
    make_procedural_hdri,
)

_SUPPORTED_DROP_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

_PBR_VERT_SRC = """
#version 120
uniform mat4 uLightSpaceMatrix;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec2 vUV;
varying vec3 vColor;
varying vec4 vLightSpacePos;

void main() {
    vWorldPos = gl_Vertex.xyz;
    vWorldNormal = normalize(gl_Normal);
    vUV = gl_MultiTexCoord0.xy;
    vColor = gl_Color.rgb;
    vLightSpacePos = uLightSpaceMatrix * vec4(gl_Vertex.xyz, 1.0);
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
}
"""

_PBR_FRAG_SRC = """
#version 120
uniform vec3 uCamPos;
uniform sampler2D uAlbedoTex;
uniform sampler2D uMRTex;
uniform sampler2D uNormalTex;
uniform sampler2D uHeightTex;
uniform sampler2D uEnvTex;
uniform sampler2D uShadowMap;
uniform int uHasAlbedoTex;
uniform int uHasMRTex;
uniform int uHasNormalTex;
uniform int uHasHeightTex;
uniform int uHasEnvTex;
uniform int uShadowsEnabled;
uniform float uParallaxScale;
uniform float uLightYaw;
uniform float uEnvIntensity;
uniform vec3 uKeyLightDir;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec2 vUV;
varying vec3 vColor;
varying vec4 vLightSpacePos;

const float PI = 3.14159265359;

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-5);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return GeometrySchlickGGX(max(dot(N, V), 0.0), roughness)
         * GeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 FresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec2 envBRDFApprox(float roughness, float NdotV) {
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}

mat3 computeTBN(vec3 N, vec3 pos, vec2 uv) {
    vec3 dp1 = dFdx(pos);
    vec3 dp2 = dFdy(pos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);

    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    return mat3(T * invmax, B * invmax, N);
}

vec2 parallaxOcclusionMap(vec2 uv, vec3 viewDirTS, float heightScale) {
    float numLayers = mix(24.0, 10.0, clamp(abs(viewDirTS.z), 0.0, 1.0));
    float layerDepth = 1.0 / numLayers;
    float currentLayerDepth = 0.0;

    // Project view ray onto UV plane (clamp z to prevent grazing-angle stretching)
    vec2 P = (viewDirTS.xy / max(abs(viewDirTS.z), 0.28)) * heightScale;
    vec2 deltaUV = P / numLayers;

    vec2 currentUV = uv;
    float currentDepth = 1.0 - texture2D(uHeightTex, currentUV).r;

    for (int i = 0; i < 24; i++) {
        if (currentLayerDepth >= currentDepth) {
            break;
        }
        currentUV -= deltaUV;
        currentDepth = 1.0 - texture2D(uHeightTex, currentUV).r;
        currentLayerDepth += layerDepth;
    }

    // Linear interpolation between final & previous layer for smooth occlusion
    vec2 prevUV = currentUV + deltaUV;
    float afterDepth = currentDepth - currentLayerDepth;
    float beforeDepth = (1.0 - texture2D(uHeightTex, prevUV).r) - (currentLayerDepth - layerDepth);
    float denom = afterDepth - beforeDepth;
    float weight = (abs(denom) > 1e-5) ? clamp(afterDepth / denom, 0.0, 1.0) : 0.0;
    return mix(currentUV, prevUV, weight);
}

float parallaxSelfShadow(vec2 uv, vec3 lightDirTS, float heightScale) {
    if (lightDirTS.z <= 0.02) return 0.35;
    float startHeight = texture2D(uHeightTex, uv).r;
    vec2 stepUV = (lightDirTS.xy / max(lightDirTS.z, 0.35)) * heightScale / 8.0;
    float stepH = (1.0 - startHeight) / 8.0;
    float curH = startHeight;
    vec2 curUV = uv;
    float shadow = 0.0;
    for (int i = 1; i <= 8; i++) {
        curUV += stepUV;
        curH += stepH;
        float sampleH = texture2D(uHeightTex, curUV).r;
        float diff = sampleH - curH;
        if (diff > 0.0) {
            shadow = max(shadow, clamp(diff * 3.2, 0.0, 0.72));
        }
    }
    return 1.0 - shadow;
}

float sampleShadowPCF(vec4 lightSpacePos, vec3 N, vec3 L) {
    vec3 proj = lightSpacePos.xyz / max(lightSpacePos.w, 1e-5);
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 1.0;
    }
    float bias = max(0.005 * (1.0 - max(dot(N, L), 0.0)), 0.0015);
    float texel = 1.0 / 1024.0;
    float occ = 0.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            float d = texture2D(uShadowMap, proj.xy + vec2(float(x), float(y)) * texel).r;
            occ += (proj.z - bias > d) ? 1.0 : 0.0;
        }
    }
    occ /= 9.0;
    return 1.0 - occ * 0.78;
}

vec3 evalDirLight(vec3 L, vec3 radiance, vec3 N, vec3 V, vec3 albedo, float metallic, float roughness, vec3 F0) {
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);

    float D = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    vec3 F = FresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 spec = (D * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + spec) * radiance * NdotL;
}

vec3 rotY(vec3 v, float a) {
    float c = cos(a);
    float s = sin(a);
    return vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

vec2 dirToEquirectUV(vec3 d) {
    vec3 rd = rotY(normalize(d), -uLightYaw);
    float u = atan(rd.z, rd.x) / (2.0 * PI) + 0.5;
    float v = asin(clamp(rd.y, -1.0, 1.0)) / PI + 0.5;
    return vec2(u, v);
}

vec3 studioEnv(vec3 dir, float roughness) {
    float t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ground = vec3(0.04, 0.045, 0.055);
    vec3 horizon = vec3(0.14, 0.16, 0.20);
    vec3 zenith = vec3(0.32, 0.38, 0.48);
    vec3 env = mix(ground, horizon, smoothstep(0.0, 0.5, t));
    env = mix(env, zenith, smoothstep(0.45, 1.0, t));
    // Studio softbox highlights for crisp metallic & glossy roughness read (rotate with uLightYaw)
    vec3 sb1Dir = rotY(normalize(vec3(0.42, 0.78, 0.46)), uLightYaw);
    vec3 sb2Dir = rotY(normalize(vec3(-0.65, 0.45, -0.55)), uLightYaw);
    float softbox1 = pow(max(dot(dir, sb1Dir), 0.0), mix(64.0, 3.0, roughness));
    float softbox2 = pow(max(dot(dir, sb2Dir), 0.0), mix(36.0, 3.0, roughness));
    env += vec3(1.15, 1.12, 1.06) * softbox1 * (1.2 - roughness * 0.85);
    env += vec3(0.55, 0.68, 0.90) * softbox2 * (0.9 - roughness * 0.7);
    return env;
}

void main() {
    vec3 geoN = normalize(vWorldNormal);
    if (!gl_FrontFacing) geoN = -geoN;
    vec3 V = normalize(uCamPos - vWorldPos);

    vec2 uv = vUV;
    mat3 TBN = mat3(1.0);
    if (uHasNormalTex == 1 || (uHasHeightTex == 1 && uParallaxScale > 0.0005)) {
        TBN = computeTBN(geoN, vWorldPos, vUV);
    }
    if (uHasHeightTex == 1 && uParallaxScale > 0.0005) {
        vec3 viewDirTS = normalize(vec3(dot(V, TBN[0]), dot(V, TBN[1]), dot(V, TBN[2])));
        uv = parallaxOcclusionMap(vUV, viewDirTS, uParallaxScale);
    }

    vec3 srgbAlbedo = (uHasAlbedoTex == 1) ? texture2D(uAlbedoTex, uv).rgb : vColor;
    vec3 albedo = pow(max(srgbAlbedo, vec3(0.0)), vec3(2.2));

    float roughness = 0.55;
    float metallic = 0.0;
    if (uHasMRTex == 1) {
        vec3 mr = texture2D(uMRTex, uv).rgb;
        roughness = clamp(mr.g, 0.04, 1.0);
        metallic = clamp(mr.b, 0.0, 1.0);
    }

    vec3 N = geoN;
    if (uHasNormalTex == 1) {
        vec3 mapN = texture2D(uNormalTex, uv).rgb * 2.0 - 1.0;
        N = normalize(TBN * mapN);
    }

    vec3 R = reflect(-V, N);
    float NdotV = max(dot(N, V), 0.0);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    vec3 F_env = FresnelSchlickRoughness(NdotV, F0, roughness);
    vec3 kD_env = (vec3(1.0) - F_env) * (1.0 - metallic);
    vec2 brdf = envBRDFApprox(roughness, NdotV);
    vec3 specWeight = F_env * brdf.x + vec3(brdf.y);
    vec3 color = vec3(0.0);

    vec3 keyL = normalize(uKeyLightDir);
    float meshShadow = 1.0;
    float microShadow = 1.0;
    if (uShadowsEnabled == 1) {
        meshShadow = sampleShadowPCF(vLightSpacePos, geoN, keyL);
        if (uHasHeightTex == 1 && uParallaxScale > 0.0005) {
            vec3 lightDirTS = normalize(vec3(dot(keyL, TBN[0]), dot(keyL, TBN[1]), dot(keyL, TBN[2])));
            microShadow = parallaxSelfShadow(uv, lightDirTS, uParallaxScale);
        }
    }
    float shadowFactor = meshShadow * microShadow;

    if (uHasEnvTex == 1) {
        // Equirectangular HDRI Image-Based Lighting (diffuse irradiance + GGX roughness-convolved specular)
        vec2 uvN = dirToEquirectUV(N);
        vec2 uvR = dirToEquirectUV(R);
        vec3 irr = 0.5 * (
            texture2D(uEnvTex, uvN, 6.5).rgb +
            texture2D(uEnvTex, uvN, 8.0).rgb
        );
        float mipLod = pow(roughness, 0.75) * 8.0;
        vec3 specSample = texture2D(uEnvTex, uvR, mipLod).rgb;
        // Rough surfaces blend smoothly into hemispherical irradiance so matte materials never look shiny
        vec3 specEnv = mix(specSample, irr, roughness * roughness);
        // Apply directional shadow attenuation while keeping soft ambient bounce
        float iblShadow = mix(0.28, 1.0, shadowFactor);
        vec3 diffuseIBL = kD_env * albedo * irr * iblShadow;
        vec3 specIBL = specEnv * specWeight * mix(0.35, 1.0, shadowFactor);
        color = (diffuseIBL + specIBL) * uEnvIntensity;
    } else {
        // High-contrast 3-point studio lighting (warm key, subtle cool fill, crisp rim — rotates with uLightYaw)
        vec3 Lo = vec3(0.0);
        Lo += evalDirLight(keyL, vec3(2.15, 2.05, 1.92), N, V, albedo, metallic, roughness, F0) * shadowFactor;
        Lo += evalDirLight(rotY(normalize(vec3(-3.0, 1.2, 1.6)), uLightYaw), vec3(0.42, 0.50, 0.65), N, V, albedo, metallic, roughness, F0);
        Lo += evalDirLight(rotY(normalize(vec3(-0.8, 2.0, -3.0)), uLightYaw), vec3(0.95, 1.05, 1.25), N, V, albedo, metallic, roughness, F0);

        // Subtle procedural studio IBL ambient + specular reflection
        vec3 irradiance = mix(vec3(0.06, 0.07, 0.09), vec3(0.20, 0.23, 0.28), N.y * 0.5 + 0.5);
        vec3 diffuseIBL = kD_env * albedo * irradiance * mix(0.55, 1.0, microShadow);
        vec3 specIBL = studioEnv(R, roughness) * specWeight * mix(0.45, 1.0, shadowFactor);
        color = (Lo + diffuseIBL + specIBL) * uEnvIntensity;
    }

    // ACES filmic tone mapping & linear -> sRGB gamma
    color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));

    gl_FragColor = vec4(color, 1.0);
}
"""

_SKYBOX_VERT_SRC = """
#version 120
varying vec2 vNDC;
void main() {
    vNDC = gl_Vertex.xy;
    gl_Position = vec4(gl_Vertex.xy, 0.9999, 1.0);
}
"""

_SKYBOX_FRAG_SRC = """
#version 120
uniform sampler2D uEnvTex;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform float uTanHalfFov;
uniform float uAspect;
uniform float uLightYaw;
uniform float uEnvIntensity;
uniform float uBlurBias;

varying vec2 vNDC;
const float PI = 3.14159265359;

vec3 rotY(vec3 v, float a) {
    float c = cos(a);
    float s = sin(a);
    return vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

void main() {
    vec3 ray = normalize(
        uCamFwd
        + uCamRight * (vNDC.x * uAspect * uTanHalfFov)
        + uCamUp * (vNDC.y * uTanHalfFov)
    );
    vec3 rd = rotY(ray, -uLightYaw);
    float u = atan(rd.z, rd.x) / (2.0 * PI) + 0.5;
    float v = asin(clamp(rd.y, -1.0, 1.0)) / PI + 0.5;
    vec3 color = texture2D(uEnvTex, vec2(u, v), uBlurBias).rgb * uEnvIntensity * 0.85;
    color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
    gl_FragColor = vec4(color, 1.0);
}
"""

_SHADOW_DEPTH_VERT_SRC = """
#version 120
uniform mat4 uLightSpaceMatrix;
void main() {
    gl_Position = uLightSpaceMatrix * vec4(gl_Vertex.xyz, 1.0);
}
"""

_SHADOW_DEPTH_FRAG_SRC = """
#version 120
void main() {
    gl_FragColor = vec4(gl_FragCoord.z, 0.0, 0.0, 1.0);
}
"""

_FLOOR_SHADOW_VERT_SRC = """
#version 120
uniform mat4 uLightSpaceMatrix;
varying vec4 vLightSpacePos;
varying vec2 vFloorXZ;
void main() {
    vLightSpacePos = uLightSpaceMatrix * vec4(gl_Vertex.xyz, 1.0);
    vFloorXZ = gl_Vertex.xz;
    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;
}
"""

_FLOOR_SHADOW_FRAG_SRC = """
#version 120
uniform sampler2D uShadowMap;
varying vec4 vLightSpacePos;
varying vec2 vFloorXZ;
void main() {
    vec3 proj = vLightSpacePos.xyz / max(vLightSpacePos.w, 1e-5);
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        discard;
    }
    float texel = 1.0 / 1024.0;
    float occ = 0.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            float d = texture2D(uShadowMap, proj.xy + vec2(float(x), float(y)) * texel).r;
            occ += (proj.z - 0.0025 > d) ? 1.0 : 0.0;
        }
    }
    occ /= 9.0;
    float radialFade = smoothstep(3.8, 1.4, length(vFloorXZ));
    float alpha = occ * 0.55 * radialFade;
    if (alpha < 0.01) discard;
    gl_FragColor = vec4(0.02, 0.025, 0.035, alpha);
}
"""


def _compute_auto_smooth_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    crease_cos: float = 0.82,
) -> np.ndarray:
    """Compute Blender-style Auto-Smooth vertex normals welded across UV seams."""
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros_like(vertices, dtype=np.float32)

    safe_v = np.clip(np.nan_to_num(vertices, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6).astype(
        np.float32, copy=False
    )
    f = faces.astype(np.int64, copy=False)
    v0 = safe_v[f[:, 0]]
    v1 = safe_v[f[:, 1]]
    v2 = safe_v[f[:, 2]]
    face_cross = np.cross(v1 - v0, v2 - v0).astype(np.float32)

    # Weld vertices by quantized 3D position so UV-split corners share smooth normals
    q = np.round(safe_v * 1e4).astype(np.int64)
    q_view = np.ascontiguousarray(q).view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
    _, inv = np.unique(q_view, return_inverse=True)
    num_unique = int(inv.max()) + 1 if len(inv) > 0 else 0

    welded_acc = np.zeros((num_unique, 3), dtype=np.float32)
    np.add.at(welded_acc, inv[f[:, 0]], face_cross)
    np.add.at(welded_acc, inv[f[:, 1]], face_cross)
    np.add.at(welded_acc, inv[f[:, 2]], face_cross)
    w_len = np.maximum(np.linalg.norm(welded_acc, axis=-1, keepdims=True), 1e-8)
    welded_unit = welded_acc / w_len

    # Keep sharp hard edges (> 60° crease, e.g. cube corners) crisp via per-vertex raw face normal
    raw_acc = np.zeros_like(vertices, dtype=np.float32)
    np.add.at(raw_acc, f[:, 0], face_cross)
    np.add.at(raw_acc, f[:, 1], face_cross)
    np.add.at(raw_acc, f[:, 2], face_cross)
    r_len = np.maximum(np.linalg.norm(raw_acc, axis=-1, keepdims=True), 1e-8)
    raw_unit = raw_acc / r_len

    smooth_per_vert = welded_unit[inv]
    cos_angle = np.sum(raw_unit * smooth_per_vert, axis=-1, keepdims=True)
    result = np.where(cos_angle >= crease_cos, smooth_per_vert, raw_unit)
    out_len = np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-8)
    return np.ascontiguousarray(result / out_len, dtype=np.float32)


def _ortho(left: float, right: float, bottom: float, top: float, z_near: float, z_far: float) -> np.ndarray:
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (z_far - z_near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(z_far + z_near) / (z_far - z_near)
    m[3, 3] = 1.0
    return m


def _perspective(fovy_deg: float, aspect: float, z_near: float, z_far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (z_far + z_near) / (z_near - z_far)
    m[2, 3] = (2.0 * z_far * z_near) / (z_near - z_far)
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = center - eye
    f = f / max(float(np.linalg.norm(f)), 1e-6)
    s = np.cross(f, up)
    s = s / max(float(np.linalg.norm(s)), 1e-6)
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


class _GLSceneCanvas(QOpenGLWidget):
    """QOpenGLWidget rendering studio ground grid, axes, and VBO mesh/point cloud."""

    file_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)

        self.setMinimumSize(300, 240)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Orbit camera state
        self._yaw: float = 20.0
        self._pitch: float = -12.0
        self._distance: float = 3.0
        self._target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._last_mouse: QPoint | None = None
        self._drag_mode: str = ""

        # Display options
        self._display_mode: str = "pbr"  # "pbr" | "mesh" | "normals" | "points"
        self._wireframe: bool = False

        # CPU staging buffers (normalized to centered unit-ish bounds for easy orbiting)
        self._vertices: np.ndarray | None = None
        self._colors: np.ndarray | None = None
        self._normals: np.ndarray | None = None
        self._normal_colors: np.ndarray | None = None
        self._uvs: np.ndarray | None = None
        self._texture_image: Image.Image | None = None
        self._mr_image: Image.Image | None = None
        self._normal_image: Image.Image | None = None
        self._height_image: Image.Image | None = None
        self._parallax_scale: float = 0.035
        self._light_yaw_rad: float = 0.0
        self._env_intensity: float = 1.0
        self._env_image: np.ndarray | None = None
        self._env_dirty: bool = False
        self._env_blur_backdrop: bool = True
        self._shadows_enabled: bool = True
        self._smooth_normals: bool = True
        self._show_grid: bool = True
        self._raw_normals: np.ndarray | None = None
        self._smooth_normals_buf: np.ndarray | None = None
        self._env_sun_dir = np.array([2.4, 2.8, 2.6], dtype=np.float32)
        self._env_sun_dir /= float(np.linalg.norm(self._env_sun_dir))
        self._faces: np.ndarray | None = None
        self._buffers_dirty: bool = False
        self._normals_dirty: bool = False
        self._shadow_dirty: bool = True
        self._cached_light_vp: np.ndarray = np.eye(4, dtype=np.float32)
        self._uniform_cache: dict[tuple[int, str], int] = {}

        # OpenGL buffer & shader handles
        self._gl_ready: bool = False
        self._pbr_program: int | None = None
        self._skybox_program: int | None = None
        self._shadow_program: int | None = None
        self._floor_shadow_program: int | None = None
        self._shadow_fbo: int | None = None
        self._shadow_tex_id: int | None = None
        self._vbo_pos: int | None = None
        self._vbo_col: int | None = None
        self._vbo_nrm: int | None = None
        self._vbo_nrm_col: int | None = None
        self._vbo_uv: int | None = None
        self._tex_id: int | None = None
        self._tex_mr_id: int | None = None
        self._tex_normal_id: int | None = None
        self._tex_height_id: int | None = None
        self._tex_env_id: int | None = None
        self._ebo: int | None = None
        self._wire_edges: np.ndarray | None = None
        self._floor_y: float = -1.1
        self._vertex_count: int = 0
        self._index_count: int = 0

    @property
    def has_geometry(self) -> bool:
        return self._vertices is not None and len(self._vertices) > 0

    def set_mesh_data(
        self,
        vertices: np.ndarray,
        colors: np.ndarray,
        normals: np.ndarray,
        faces: np.ndarray,
        uvs: np.ndarray | None = None,
        texture_image: Image.Image | None = None,
        metallic_roughness_image: Image.Image | None = None,
        normal_image: Image.Image | None = None,
        height_image: Image.Image | None = None,
        preserve_camera: bool = False,
        wireframe_edges: np.ndarray | None = None,
    ) -> None:
        """Load 3D geometry (+ optional PBR textures), normalize/center, and schedule GPU upload."""
        if len(vertices) == 0:
            self.clear_mesh()
            return

        self._wire_edges = (
            np.ascontiguousarray(wireframe_edges.reshape(-1), dtype=np.uint32)
            if wireframe_edges is not None and len(wireframe_edges) > 0
            else None
        )

        verts = np.ascontiguousarray(vertices, dtype=np.float32)
        finite_mask = np.isfinite(verts).all(axis=1)
        if not bool(finite_mask.all()):
            verts = np.nan_to_num(verts, nan=0.0, posinf=0.0, neginf=0.0)
        ref_verts = verts[finite_mask].astype(np.float64) if bool(finite_mask.any()) else verts.astype(np.float64)
        # Center using median (robust against depth outliers) and normalize scale in float64
        center = np.median(ref_verts, axis=0)
        centered = verts.astype(np.float64) - center
        radii = np.linalg.norm(ref_verts - center, axis=1)
        scale = float(np.percentile(radii, 92)) if len(radii) > 0 else 1.0
        if not np.isfinite(scale) or scale < 1e-4:
            scale = 1.0
        normalized = np.ascontiguousarray(
            np.clip(centered / scale * 1.4, -1e4, 1e4), dtype=np.float32
        )
        self._floor_y = (
            float(normalized[finite_mask, 1].min())
            if bool(finite_mask.any())
            else -1.1
        )

        if colors is None:
            cols = np.full((len(verts), 3), 0.78, dtype=np.float32)
        else:
            cols = np.ascontiguousarray(colors.clip(0.0, 1.0), dtype=np.float32)
        nrm = normals.astype(np.float32)
        nrm_len = np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
        unit_nrm = np.ascontiguousarray(nrm / nrm_len, dtype=np.float32)

        faces_u32 = np.ascontiguousarray(faces, dtype=np.uint32)
        smooth_nrm = (
            _compute_auto_smooth_normals(normalized, faces_u32)
            if len(faces_u32) > 0
            else unit_nrm
        )
        active_nrm = smooth_nrm if self._smooth_normals else unit_nrm
        nrm_cols = np.ascontiguousarray((active_nrm * 0.5 + 0.5).clip(0.0, 1.0), dtype=np.float32)

        self._vertices = normalized
        self._colors = cols
        self._raw_normals = unit_nrm
        self._smooth_normals_buf = smooth_nrm
        self._normals = active_nrm
        self._normal_colors = nrm_cols
        if uvs is not None and len(uvs) == len(normalized) and texture_image is not None:
            self._uvs = np.ascontiguousarray(uvs[:, :2], dtype=np.float32)
            self._texture_image = texture_image.convert("RGB")
            self._mr_image = (
                metallic_roughness_image.convert("RGB")
                if metallic_roughness_image is not None
                else None
            )
            self._normal_image = normal_image.convert("RGB") if normal_image is not None else None
            self._height_image = height_image.convert("RGB") if height_image is not None else None
        else:
            self._uvs = None
            self._texture_image = None
            self._mr_image = None
            self._normal_image = None
            self._height_image = None
        self._faces = np.ascontiguousarray(faces, dtype=np.uint32)
        self._vertex_count = len(normalized)
        self._index_count = int(self._faces.size)
        self._buffers_dirty = True
        self._normals_dirty = False
        self._shadow_dirty = True

        if not preserve_camera:
            self.reset_camera()
        self.update()

    def clear_mesh(self) -> None:
        self._vertices = None
        self._colors = None
        self._raw_normals = None
        self._smooth_normals_buf = None
        self._normals = None
        self._normal_colors = None
        self._uvs = None
        self._texture_image = None
        self._mr_image = None
        self._normal_image = None
        self._height_image = None
        self._faces = None
        self._vertex_count = 0
        self._index_count = 0
        self._buffers_dirty = True
        self.update()

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode
        self.update()

    def set_wireframe(self, enabled: bool) -> None:
        self._wireframe = enabled
        self.update()

    def set_parallax_scale(self, scale: float) -> None:
        self._parallax_scale = max(0.0, min(0.15, float(scale)))
        self.update()

    def set_light_yaw_deg(self, degrees: float) -> None:
        self._light_yaw_rad = math.radians(float(degrees))
        self._shadow_dirty = True
        self.update()

    def set_light_intensity(self, intensity: float) -> None:
        self._env_intensity = max(0.0, min(5.0, float(intensity)))
        self.update()

    def set_environment_map(self, hdr_rgb32: np.ndarray | None) -> None:
        self._env_image = (
            np.ascontiguousarray(hdr_rgb32, dtype=np.float32) if hdr_rgb32 is not None else None
        )
        # Extract dominant upper-hemisphere light direction from HDRI so shadows follow the sun/softbox
        if self._env_image is not None and self._env_image.ndim == 3:
            h, w = self._env_image.shape[:2]
            lum = (
                0.2126 * self._env_image[..., 0]
                + 0.7152 * self._env_image[..., 1]
                + 0.0722 * self._env_image[..., 2]
            )
            top_h = max(1, int(h * 0.48))
            idx = int(np.argmax(lum[:top_h]))
            py, px = divmod(idx, w)
            u = (px + 0.5) / w
            v = (py + 0.5) / h
            phi = (u - 0.5) * (2.0 * math.pi)
            theta = max(0.28, (0.5 - v) * math.pi)
            self._env_sun_dir = np.array(
                [math.cos(theta) * math.cos(phi), math.sin(theta), math.cos(theta) * math.sin(phi)],
                dtype=np.float32,
            )
        else:
            d = np.array([2.4, 2.8, 2.6], dtype=np.float32)
            self._env_sun_dir = d / float(np.linalg.norm(d))
        self._env_dirty = True
        self._shadow_dirty = True
        self.update()

    def set_env_blur(self, blurred: bool) -> None:
        self._env_blur_backdrop = bool(blurred)
        self.update()

    def set_shadows_enabled(self, enabled: bool) -> None:
        self._shadows_enabled = bool(enabled)
        self._shadow_dirty = True
        self.update()

    def set_smooth_normals(self, enabled: bool) -> None:
        self._smooth_normals = bool(enabled)
        if self._raw_normals is not None and self._smooth_normals_buf is not None:
            active_nrm = self._smooth_normals_buf if self._smooth_normals else self._raw_normals
            self._normals = active_nrm
            self._normal_colors = np.ascontiguousarray(
                (active_nrm * 0.5 + 0.5).clip(0.0, 1.0), dtype=np.float32
            )
            self._normals_dirty = True
        self.update()

    def set_show_grid(self, enabled: bool) -> None:
        self._show_grid = bool(enabled)
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 18.0
        self._pitch = -10.0
        self._distance = 3.2
        self._target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.update()

    # --- OpenGL lifecycle ---

    def _compile_shader_pair(self, vert_src: str, frag_src: str) -> int | None:
        from OpenGL import GL

        try:
            vs = GL.glCreateShader(GL.GL_VERTEX_SHADER)
            GL.glShaderSource(vs, vert_src)
            GL.glCompileShader(vs)
            if not GL.glGetShaderiv(vs, GL.GL_COMPILE_STATUS):
                GL.glDeleteShader(vs)
                return None

            fs = GL.glCreateShader(GL.GL_FRAGMENT_SHADER)
            GL.glShaderSource(fs, frag_src)
            GL.glCompileShader(fs)
            if not GL.glGetShaderiv(fs, GL.GL_COMPILE_STATUS):
                GL.glDeleteShader(vs)
                GL.glDeleteShader(fs)
                return None

            prog = GL.glCreateProgram()
            GL.glAttachShader(prog, vs)
            GL.glAttachShader(prog, fs)
            GL.glLinkProgram(prog)
            GL.glDeleteShader(vs)
            GL.glDeleteShader(fs)
            if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
                GL.glDeleteProgram(prog)
                return None
            return int(prog)
        except Exception:  # noqa: BLE001
            return None

    def initializeGL(self) -> None:
        from OpenGL import GL

        GL.glClearColor(0.071, 0.075, 0.086, 1.0)  # #121316
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        self._pbr_program = self._compile_shader_pair(_PBR_VERT_SRC, _PBR_FRAG_SRC)
        self._skybox_program = self._compile_shader_pair(_SKYBOX_VERT_SRC, _SKYBOX_FRAG_SRC)
        self._shadow_program = self._compile_shader_pair(_SHADOW_DEPTH_VERT_SRC, _SHADOW_DEPTH_FRAG_SRC)
        self._floor_shadow_program = self._compile_shader_pair(_FLOOR_SHADOW_VERT_SRC, _FLOOR_SHADOW_FRAG_SRC)
        self._init_shadow_fbo()
        self._gl_ready = True
        if self._buffers_dirty:
            self._upload_buffers()
        if self._env_dirty:
            self._upload_env_texture()

    def _delete_buffers(self) -> None:
        from OpenGL import GL

        for attr in ("_vbo_pos", "_vbo_col", "_vbo_nrm", "_vbo_nrm_col", "_vbo_uv", "_ebo"):
            buf = getattr(self, attr)
            if buf is not None:
                try:
                    GL.glDeleteBuffers(1, [buf])
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, attr, None)

        for attr in ("_tex_id", "_tex_mr_id", "_tex_normal_id", "_tex_height_id"):
            tex = getattr(self, attr)
            if tex is not None:
                try:
                    GL.glDeleteTextures([tex])
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, attr, None)

    def _upload_texture_2d(self, pil_img: Image.Image) -> int:
        from OpenGL import GL

        flipped = pil_img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        tex_bytes = flipped.tobytes("raw", "RGB")
        tex_id = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D,
            0,
            GL.GL_RGB8,
            flipped.width,
            flipped.height,
            0,
            GL.GL_RGB,
            GL.GL_UNSIGNED_BYTE,
            tex_bytes,
        )
        try:
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        except Exception:  # noqa: BLE001
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        return tex_id

    def _upload_env_texture(self) -> None:
        from OpenGL import GL

        self._env_dirty = False
        if self._tex_env_id is not None:
            try:
                GL.glDeleteTextures([self._tex_env_id])
            except Exception:  # noqa: BLE001
                pass
            self._tex_env_id = None

        if self._env_image is None or self._env_image.ndim != 3 or self._env_image.shape[2] != 3:
            return

        # Flip vertically so v=1 is zenith (+Y) and v=0 is ground (-Y)
        flipped = np.ascontiguousarray(self._env_image[::-1, :, :], dtype=np.float32)
        h, w = flipped.shape[:2]
        tex_id = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        try:
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGB16F,
                w,
                h,
                0,
                GL.GL_RGB,
                GL.GL_FLOAT,
                flipped,
            )
        except Exception:  # noqa: BLE001
            ldr = (np.clip(flipped, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGB8,
                w,
                h,
                0,
                GL.GL_RGB,
                GL.GL_UNSIGNED_BYTE,
                ldr,
            )
        try:
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        except Exception:  # noqa: BLE001
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        self._tex_env_id = tex_id

    def _upload_buffers(self) -> None:
        from OpenGL import GL

        self._delete_buffers()
        self._buffers_dirty = False
        if (
            not self.has_geometry
            or self._vertices is None
            or self._colors is None
            or self._normals is None
            or self._normal_colors is None
        ):
            return

        self._vbo_pos = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_pos)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._vertices.nbytes, self._vertices, GL.GL_STATIC_DRAW)

        self._vbo_col = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_col)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._colors.nbytes, self._colors, GL.GL_STATIC_DRAW)

        self._vbo_nrm = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_nrm)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._normals.nbytes, self._normals, GL.GL_STATIC_DRAW)

        self._vbo_nrm_col = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_nrm_col)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._normal_colors.nbytes, self._normal_colors, GL.GL_STATIC_DRAW)

        if self._uvs is not None and self._texture_image is not None:
            self._vbo_uv = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_uv)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, self._uvs.nbytes, self._uvs, GL.GL_STATIC_DRAW)
            self._tex_id = self._upload_texture_2d(self._texture_image)
            if self._mr_image is not None:
                self._tex_mr_id = self._upload_texture_2d(self._mr_image)
            if self._normal_image is not None:
                self._tex_normal_id = self._upload_texture_2d(self._normal_image)
            if self._height_image is not None:
                self._tex_height_id = self._upload_texture_2d(self._height_image)

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

        if self._faces is not None and self._index_count > 0:
            self._ebo = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ebo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, self._faces.nbytes, self._faces, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)

    def resizeGL(self, w: int, h: int) -> None:
        from OpenGL import GL

        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def _camera_eye(self) -> np.ndarray:
        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        x = self._distance * math.cos(pitch_r) * math.sin(yaw_r)
        y = self._distance * math.sin(-pitch_r)
        z = self._distance * math.cos(pitch_r) * math.cos(yaw_r)
        return self._target + np.array([x, y, z], dtype=np.float32)

    def _draw_grid_and_axes(self) -> None:
        from OpenGL import GL

        grid_y = self._floor_y
        extent = 4
        step = 0.5

        GL.glLineWidth(1.0)
        GL.glBegin(GL.GL_LINES)
        GL.glColor4f(0.16, 0.18, 0.22, 0.85)
        n = int(extent / step)
        for i in range(-n, n + 1):
            c = i * step
            GL.glVertex3f(c, grid_y, -extent)
            GL.glVertex3f(c, grid_y, extent)
            GL.glVertex3f(-extent, grid_y, c)
            GL.glVertex3f(extent, grid_y, c)

        # Origin RGB axes on the grid plane
        axis_len = 0.65
        GL.glColor3f(0.85, 0.28, 0.32)  # X (red)
        GL.glVertex3f(0.0, grid_y + 0.002, 0.0)
        GL.glVertex3f(axis_len, grid_y + 0.002, 0.0)
        GL.glColor3f(0.28, 0.78, 0.45)  # Y (green)
        GL.glVertex3f(0.0, grid_y + 0.002, 0.0)
        GL.glVertex3f(0.0, grid_y + axis_len, 0.0)
        GL.glColor3f(0.30, 0.55, 0.96)  # Z (blue)
        GL.glVertex3f(0.0, grid_y + 0.002, 0.0)
        GL.glVertex3f(0.0, grid_y + 0.002, axis_len)
        GL.glEnd()

    def _draw_skybox(self, eye: np.ndarray, aspect: float, fovy_deg: float = 45.0) -> None:
        from OpenGL import GL

        if self._tex_env_id is None or self._skybox_program is None:
            return

        fwd = self._target - eye
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up_world)
        right = right / max(float(np.linalg.norm(right)), 1e-6)
        up = np.cross(right, fwd)

        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glUseProgram(self._skybox_program)

        GL.glActiveTexture(GL.GL_TEXTURE4)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_env_id)
        for name, vals in (
            ("uCamRight", right),
            ("uCamUp", up),
            ("uCamFwd", fwd),
        ):
            loc = GL.glGetUniformLocation(self._skybox_program, name)
            if loc >= 0:
                GL.glUniform3f(loc, float(vals[0]), float(vals[1]), float(vals[2]))

        for name, val in (
            ("uTanHalfFov", math.tan(math.radians(fovy_deg) * 0.5)),
            ("uAspect", float(aspect)),
            ("uLightYaw", float(self._light_yaw_rad)),
            ("uEnvIntensity", float(self._env_intensity)),
            ("uBlurBias", 4.5 if self._env_blur_backdrop else 0.0),
        ):
            loc = GL.glGetUniformLocation(self._skybox_program, name)
            if loc >= 0:
                GL.glUniform1f(loc, val)

        loc_e = GL.glGetUniformLocation(self._skybox_program, "uEnvTex")
        if loc_e >= 0:
            GL.glUniform1i(loc_e, 4)

        GL.glBegin(GL.GL_QUADS)
        GL.glVertex2f(-1.0, -1.0)
        GL.glVertex2f(1.0, -1.0)
        GL.glVertex2f(1.0, 1.0)
        GL.glVertex2f(-1.0, 1.0)
        GL.glEnd()

        GL.glUseProgram(0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _init_shadow_fbo(self) -> None:
        from OpenGL import GL

        try:
            tex = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_DEPTH_COMPONENT24,
                1024,
                1024,
                0,
                GL.GL_DEPTH_COMPONENT,
                GL.GL_FLOAT,
                None,
            )
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_BORDER)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_BORDER)
            GL.glTexParameterfv(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_BORDER_COLOR, (1.0, 1.0, 1.0, 1.0))

            fbo = int(GL.glGenFramebuffers(1))
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
            GL.glFramebufferTexture2D(
                GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, tex, 0
            )
            GL.glDrawBuffer(GL.GL_NONE)
            GL.glReadBuffer(GL.GL_NONE)
            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            if status == GL.GL_FRAMEBUFFER_COMPLETE:
                self._shadow_fbo = fbo
                self._shadow_tex_id = tex
            else:
                GL.glDeleteFramebuffers(1, [fbo])
                GL.glDeleteTextures([tex])
        except Exception:  # noqa: BLE001
            self._shadow_fbo = None
            self._shadow_tex_id = None

    def _current_key_light_dir(self) -> np.ndarray:
        c = math.cos(self._light_yaw_rad)
        s = math.sin(self._light_yaw_rad)
        vx, vy, vz = float(self._env_sun_dir[0]), float(self._env_sun_dir[1]), float(self._env_sun_dir[2])
        d = np.array([vx * c + vz * s, vy, -vx * s + vz * c], dtype=np.float32)
        return d / max(float(np.linalg.norm(d)), 1e-6)

    def _uloc(self, program: int, name: str) -> int:
        key = (program, name)
        loc = self._uniform_cache.get(key)
        if loc is None:
            from OpenGL import GL

            loc = int(GL.glGetUniformLocation(program, name))
            self._uniform_cache[key] = loc
        return loc

    def _upload_normals_only(self) -> None:
        from OpenGL import GL

        self._normals_dirty = False
        if self._vbo_nrm is None or self._vbo_nrm_col is None or self._normals is None or self._normal_colors is None:
            self._buffers_dirty = True
            return
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_nrm)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._normals.nbytes, self._normals, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_nrm_col)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._normal_colors.nbytes, self._normal_colors, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def _render_shadow_map(self, light_dir: np.ndarray) -> np.ndarray:
        from OpenGL import GL

        light_pos = light_dir * 5.0
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(light_dir, up))) > 0.96:
            up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        light_view = _look_at(light_pos, np.zeros(3, dtype=np.float32), up)
        light_proj = _ortho(-2.4, 2.4, -2.4, 2.4, 0.5, 11.5)
        light_vp = np.ascontiguousarray(light_proj @ light_view, dtype=np.float32)

        if (
            not self._shadows_enabled
            or self._shadow_fbo is None
            or self._shadow_program is None
            or not self.has_geometry
            or self._vbo_pos is None
            or self._ebo is None
            or self._index_count <= 0
        ):
            return light_vp

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._shadow_fbo)
        GL.glViewport(0, 0, 1024, 1024)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glClearDepth(1.0)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)

        GL.glUseProgram(self._shadow_program)
        loc_m = GL.glGetUniformLocation(self._shadow_program, "uLightSpaceMatrix")
        if loc_m >= 0:
            GL.glUniformMatrix4fv(loc_m, 1, GL.GL_TRUE, light_vp)

        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_pos)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, ctypes.c_void_p(0))
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ebo)
        GL.glDrawElements(GL.GL_TRIANGLES, self._index_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))

        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glUseProgram(0)

        # Restore QOpenGLWidget's default framebuffer & viewport
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr)))
        return light_vp

    def _draw_floor_shadow(self, light_vp: np.ndarray) -> None:
        from OpenGL import GL

        if (
            not self._shadows_enabled
            or self._shadow_tex_id is None
            or self._floor_shadow_program is None
            or not self.has_geometry
            or self._index_count <= 0
        ):
            return

        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glUseProgram(self._floor_shadow_program)

        loc_m = GL.glGetUniformLocation(self._floor_shadow_program, "uLightSpaceMatrix")
        if loc_m >= 0:
            GL.glUniformMatrix4fv(loc_m, 1, GL.GL_TRUE, light_vp)
        loc_s = GL.glGetUniformLocation(self._floor_shadow_program, "uShadowMap")
        if loc_s >= 0:
            GL.glUniform1i(loc_s, 5)

        GL.glActiveTexture(GL.GL_TEXTURE5)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._shadow_tex_id)

        y = self._floor_y + 0.002
        ext = 4.0
        GL.glBegin(GL.GL_QUADS)
        GL.glVertex3f(-ext, y, -ext)
        GL.glVertex3f(ext, y, -ext)
        GL.glVertex3f(ext, y, ext)
        GL.glVertex3f(-ext, y, ext)
        GL.glEnd()

        GL.glUseProgram(0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glDepthMask(GL.GL_TRUE)

    def paintGL(self) -> None:
        from OpenGL import GL

        if self._buffers_dirty and self._gl_ready:
            self._upload_buffers()
            self._normals_dirty = False
            self._shadow_dirty = True
        elif self._normals_dirty and self._gl_ready:
            self._upload_normals_only()
        if self._env_dirty and self._gl_ready:
            self._upload_env_texture()
            self._shadow_dirty = True

        key_light_dir = self._current_key_light_dir()
        if self._shadow_dirty:
            self._cached_light_vp = self._render_shadow_map(key_light_dir)
            self._shadow_dirty = False
        light_vp = self._cached_light_vp

        # Re-assert depth state every frame (QPainter / Qt can reset GL state between frames)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glClearDepth(1.0)
        GL.glClearColor(0.071, 0.075, 0.086, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        w = max(1, self.width())
        h = max(1, self.height())
        aspect = w / h
        eye = self._camera_eye()
        if self._tex_env_id is not None:
            self._draw_skybox(eye, aspect, fovy_deg=45.0)
        proj = _perspective(45.0, aspect, 0.05, 100.0)
        view = _look_at(
            eye,
            self._target,
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )

        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(proj.T)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadMatrixf(view.T)

        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        if self._show_grid:
            self._draw_grid_and_axes()
        self._draw_floor_shadow(light_vp)

        if not self.has_geometry or self._vbo_pos is None:
            return

        use_pbr = (
            self._display_mode == "pbr"
            and self._pbr_program is not None
            and self._vbo_nrm is not None
            and self._ebo is not None
            and self._index_count > 0
        )
        has_albedo_tex = self._tex_id is not None and self._vbo_uv is not None
        has_mr_tex = self._tex_mr_id is not None and self._vbo_uv is not None
        has_normal_tex = self._tex_normal_id is not None and self._vbo_uv is not None
        has_height_tex = self._tex_height_id is not None and self._vbo_uv is not None
        has_env_tex = self._tex_env_id is not None
        use_unlit_texture = (
            self._display_mode == "mesh"
            and has_albedo_tex
            and self._ebo is not None
            and self._index_count > 0
        )
        color_vbo = self._vbo_nrm_col if self._display_mode == "normals" else self._vbo_col

        GL.glDisable(GL.GL_BLEND)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_pos)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, ctypes.c_void_p(0))

        if use_pbr:
            assert self._pbr_program is not None
            GL.glUseProgram(self._pbr_program)

            eye = self._camera_eye()
            loc_cam = GL.glGetUniformLocation(self._pbr_program, "uCamPos")
            if loc_cam >= 0:
                GL.glUniform3f(loc_cam, float(eye[0]), float(eye[1]), float(eye[2]))
            loc_has_a = GL.glGetUniformLocation(self._pbr_program, "uHasAlbedoTex")
            if loc_has_a >= 0:
                GL.glUniform1i(loc_has_a, 1 if has_albedo_tex else 0)
            loc_has_mr = GL.glGetUniformLocation(self._pbr_program, "uHasMRTex")
            if loc_has_mr >= 0:
                GL.glUniform1i(loc_has_mr, 1 if has_mr_tex else 0)
            loc_has_n = GL.glGetUniformLocation(self._pbr_program, "uHasNormalTex")
            if loc_has_n >= 0:
                GL.glUniform1i(loc_has_n, 1 if has_normal_tex else 0)
            loc_has_h = GL.glGetUniformLocation(self._pbr_program, "uHasHeightTex")
            if loc_has_h >= 0:
                GL.glUniform1i(loc_has_h, 1 if has_height_tex else 0)
            loc_has_e = GL.glGetUniformLocation(self._pbr_program, "uHasEnvTex")
            if loc_has_e >= 0:
                GL.glUniform1i(loc_has_e, 1 if has_env_tex else 0)
            loc_ps = GL.glGetUniformLocation(self._pbr_program, "uParallaxScale")
            if loc_ps >= 0:
                GL.glUniform1f(loc_ps, float(self._parallax_scale))
            loc_ly = GL.glGetUniformLocation(self._pbr_program, "uLightYaw")
            if loc_ly >= 0:
                GL.glUniform1f(loc_ly, float(self._light_yaw_rad))
            loc_ei = GL.glGetUniformLocation(self._pbr_program, "uEnvIntensity")
            if loc_ei >= 0:
                GL.glUniform1f(loc_ei, float(self._env_intensity))
            loc_se = GL.glGetUniformLocation(self._pbr_program, "uShadowsEnabled")
            if loc_se >= 0:
                GL.glUniform1i(loc_se, 1 if (self._shadows_enabled and self._shadow_tex_id is not None) else 0)
            loc_lsm = GL.glGetUniformLocation(self._pbr_program, "uLightSpaceMatrix")
            if loc_lsm >= 0:
                GL.glUniformMatrix4fv(loc_lsm, 1, GL.GL_TRUE, light_vp)
            loc_kl = GL.glGetUniformLocation(self._pbr_program, "uKeyLightDir")
            if loc_kl >= 0:
                GL.glUniform3f(loc_kl, float(key_light_dir[0]), float(key_light_dir[1]), float(key_light_dir[2]))
            loc_a = GL.glGetUniformLocation(self._pbr_program, "uAlbedoTex")
            if loc_a >= 0:
                GL.glUniform1i(loc_a, 0)
            loc_mr = GL.glGetUniformLocation(self._pbr_program, "uMRTex")
            if loc_mr >= 0:
                GL.glUniform1i(loc_mr, 1)
            loc_n = GL.glGetUniformLocation(self._pbr_program, "uNormalTex")
            if loc_n >= 0:
                GL.glUniform1i(loc_n, 2)
            loc_h = GL.glGetUniformLocation(self._pbr_program, "uHeightTex")
            if loc_h >= 0:
                GL.glUniform1i(loc_h, 3)
            loc_e = GL.glGetUniformLocation(self._pbr_program, "uEnvTex")
            if loc_e >= 0:
                GL.glUniform1i(loc_e, 4)
            loc_sm = GL.glGetUniformLocation(self._pbr_program, "uShadowMap")
            if loc_sm >= 0:
                GL.glUniform1i(loc_sm, 5)

            GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_nrm)
            GL.glNormalPointer(GL.GL_FLOAT, 0, ctypes.c_void_p(0))

            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_col)
            GL.glColorPointer(3, GL.GL_FLOAT, 0, ctypes.c_void_p(0))

            if has_albedo_tex:
                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_id)
                GL.glEnableClientState(GL.GL_TEXTURE_COORD_ARRAY)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_uv)
                GL.glTexCoordPointer(2, GL.GL_FLOAT, 0, ctypes.c_void_p(0))
            if has_mr_tex:
                GL.glActiveTexture(GL.GL_TEXTURE1)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_mr_id)
            if has_normal_tex:
                GL.glActiveTexture(GL.GL_TEXTURE2)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_normal_id)
            if has_height_tex:
                GL.glActiveTexture(GL.GL_TEXTURE3)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_height_id)
            if has_env_tex:
                GL.glActiveTexture(GL.GL_TEXTURE4)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_env_id)
            if self._shadows_enabled and self._shadow_tex_id is not None:
                GL.glActiveTexture(GL.GL_TEXTURE5)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._shadow_tex_id)
            GL.glActiveTexture(GL.GL_TEXTURE0)
        elif use_unlit_texture:
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_id)
            GL.glTexEnvi(GL.GL_TEXTURE_ENV, GL.GL_TEXTURE_ENV_MODE, GL.GL_REPLACE)
            GL.glColor3f(1.0, 1.0, 1.0)
            GL.glEnableClientState(GL.GL_TEXTURE_COORD_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_uv)
            GL.glTexCoordPointer(2, GL.GL_FLOAT, 0, ctypes.c_void_p(0))
        else:
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, color_vbo)
            GL.glColorPointer(3, GL.GL_FLOAT, 0, ctypes.c_void_p(0))

        if self._display_mode == "points" or self._ebo is None or self._index_count == 0:
            GL.glPointSize(2.2)
            GL.glDrawArrays(GL.GL_POINTS, 0, self._vertex_count)
        else:
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ebo)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glDrawElements(GL.GL_TRIANGLES, self._index_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))

            if self._wireframe:
                GL.glUseProgram(0)
                GL.glDisable(GL.GL_TEXTURE_2D)
                GL.glDisableClientState(GL.GL_TEXTURE_COORD_ARRAY)
                GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
                GL.glDisableClientState(GL.GL_COLOR_ARRAY)
                GL.glEnable(GL.GL_BLEND)
                GL.glColor4f(0.12, 0.14, 0.18, 0.55)
                if self._wire_edges is not None and len(self._wire_edges) > 0:
                    # Draw clean quad perimeter edges (no hidden triangle diagonals!)
                    GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
                    GL.glDepthRange(0.0, 0.9995)
                    GL.glLineWidth(1.2)
                    GL.glDrawElements(
                        GL.GL_LINES,
                        len(self._wire_edges),
                        GL.GL_UNSIGNED_INT,
                        self._wire_edges,
                    )
                    GL.glDepthRange(0.0, 1.0)
                    GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ebo)
                else:
                    GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
                    GL.glEnable(GL.GL_POLYGON_OFFSET_LINE)
                    GL.glPolygonOffset(-1.0, -1.0)
                    GL.glDrawElements(GL.GL_TRIANGLES, self._index_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
                    GL.glDisable(GL.GL_POLYGON_OFFSET_LINE)
                    GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
                GL.glDisable(GL.GL_BLEND)

            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)

        GL.glUseProgram(0)
        for unit in (GL.GL_TEXTURE5, GL.GL_TEXTURE4, GL.GL_TEXTURE3, GL.GL_TEXTURE2, GL.GL_TEXTURE1):
            GL.glActiveTexture(unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDisable(GL.GL_TEXTURE_2D)
        GL.glDisableClientState(GL.GL_TEXTURE_COORD_ARRAY)
        GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.has_geometry:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        vw, vh = self.width(), self.height()
        card_w = min(380, max(240, vw - 80))
        card_h = 175
        card_rect = QRectF((vw - card_w) / 2, (vh - card_h) / 2, card_w, card_h)

        painter.setBrush(QColor(22, 24, 30, 200))
        painter.setPen(QPen(QColor("#323744"), 1.2, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(card_rect, 12, 12)

        painter.setFont(QFont("Segoe UI", 11, QFont.Weight.DemiBold))
        painter.setPen(QColor("#D0D4DC"))
        painter.drawText(
            QRectF(card_rect.left() + 16, card_rect.top() + 46, card_rect.width() - 32, 24),
            Qt.AlignmentFlag.AlignCenter,
            "Interactive 3D Viewport",
        )

        painter.setFont(QFont("Segoe UI", 9))
        painter.setPen(QColor("#788090"))
        painter.drawText(
            QRectF(card_rect.left() + 24, card_rect.top() + 78, card_rect.width() - 48, 56),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            "Load an image, drag & drop here, or use 'Send to' from Image Gen / Upscale.\n"
            "Left-drag: Orbit  •  Right-drag: Pan  •  Scroll: Zoom",
        )
        painter.end()

    # --- Mouse & Drag-Drop Controls ---

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_mouse = event.position().toPoint()
        if event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._drag_mode = "pan"
            else:
                self._drag_mode = "orbit"
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag_mode = "pan"

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse is None:
            return
        pos = event.position().toPoint()
        dx = pos.x() - self._last_mouse.x()
        dy = pos.y() - self._last_mouse.y()
        self._last_mouse = pos

        if self._drag_mode == "orbit":
            self._yaw -= dx * 0.45
            self._pitch = max(-85.0, min(85.0, self._pitch - dy * 0.45))
            self.update()
        elif self._drag_mode == "pan":
            pan_speed = self._distance * 0.0022
            yaw_r = math.radians(self._yaw)
            right = np.array([math.cos(yaw_r), 0.0, -math.sin(yaw_r)], dtype=np.float32)
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            self._target = self._target - right * (dx * pan_speed) + up * (dy * pan_speed)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_mouse = None
        self._drag_mode = ""

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.88 if delta > 0 else 1.14
        self._distance = max(0.35, min(25.0, self._distance * factor))
        self.update()
        event.accept()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in _SUPPORTED_DROP_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if Path(local).suffix.lower() in _SUPPORTED_DROP_EXTS:
                self.file_dropped.emit(local)
                event.acceptProposedAction()
                return
        event.ignore()


class Viewport3D(QFrame):
    """Studio 3D viewport combining a mode/export toolbar and OpenGL 3D canvas."""

    export_requested = Signal()
    file_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewportContainer")
        self._hdri_cache: dict[str, np.ndarray] = {}
        self._build_ui()
        self._populate_hdris()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Top 3D viewport toolbar
        toolbar = QFrame(self)
        toolbar.setObjectName("viewportToolbar")
        toolbar.setFixedHeight(42)

        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(14, 0, 14, 0)
        tb_layout.setSpacing(8)

        title = QLabel("3D Viewport", toolbar)
        title.setObjectName("viewportTitle")
        tb_layout.addWidget(title)

        self._stats_label = QLabel("No geometry", toolbar)
        self._stats_label.setObjectName("panelSubtitle")
        tb_layout.addWidget(self._stats_label)

        tb_layout.addStretch()

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)

        self.pbr_btn = self._make_tool_button(
            "PBR",
            "Full PBR Material (Albedo + Metallic + Roughness + Studio Lighting)",
            checkable=True,
        )
        self.mesh_btn = self._make_tool_button("Unlit", "Unlit Albedo texture / vertex colors", checkable=True)
        self.normals_btn = self._make_tool_button("Normals", "Surface normal shading", checkable=True)
        self.points_btn = self._make_tool_button("Points", "3D point cloud view", checkable=True)
        self.pbr_btn.setChecked(True)

        self._mode_group.addButton(self.pbr_btn)
        self._mode_group.addButton(self.mesh_btn)
        self._mode_group.addButton(self.normals_btn)
        self._mode_group.addButton(self.points_btn)

        self.wire_btn = self._make_tool_button("Wire", "Toggle wireframe overlay", checkable=True)
        self.lighting_btn = self._make_tool_button(
            "Lighting", "Toggle HDRI & studio lighting sidebar", checkable=True
        )
        self.lighting_btn.setChecked(True)
        self.reset_btn = self._make_tool_button("Reset", "Reset 3D camera")
        self.export_btn = self._make_tool_button("Export 3D...", "Export mesh as .glb, .fbx (+ textures), .obj, or .ply")
        self.export_btn.setEnabled(False)

        tb_layout.addWidget(self.pbr_btn)
        tb_layout.addWidget(self.mesh_btn)
        tb_layout.addWidget(self.normals_btn)
        tb_layout.addWidget(self.points_btn)
        tb_layout.addWidget(self.wire_btn)
        tb_layout.addWidget(self.lighting_btn)
        tb_layout.addWidget(self.reset_btn)
        tb_layout.addWidget(self.export_btn)

        layout.addWidget(toolbar)

        # Body: OpenGL 3D canvas + collapsible right Lighting/HDRI sidebar
        body = QWidget(self)
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        self.canvas = _GLSceneCanvas(body)
        self.canvas.file_dropped.connect(self.file_dropped.emit)
        body_layout.addWidget(self.canvas, stretch=1)

        self.lighting_sidebar = self._build_lighting_sidebar(body)
        body_layout.addWidget(self.lighting_sidebar)

        layout.addWidget(body, stretch=1)

        # Connect toolbar & lighting sidebar controls
        self.pbr_btn.clicked.connect(lambda: self.canvas.set_display_mode("pbr"))
        self.mesh_btn.clicked.connect(lambda: self.canvas.set_display_mode("mesh"))
        self.normals_btn.clicked.connect(lambda: self.canvas.set_display_mode("normals"))
        self.points_btn.clicked.connect(lambda: self.canvas.set_display_mode("points"))
        self.wire_btn.toggled.connect(self.canvas.set_wireframe)
        self.lighting_btn.toggled.connect(self.lighting_sidebar.setVisible)
        self.reset_btn.clicked.connect(lambda _checked=False: self.canvas.reset_camera())
        self.export_btn.clicked.connect(lambda _checked=False: self.export_requested.emit())

        self.hdri_dropdown.currentIndexChanged.connect(self._on_hdri_changed)
        self.hdri_add_btn.clicked.connect(lambda _c=False: self._on_import_hdri_clicked())
        self.hdri_refresh_btn.clicked.connect(lambda _c=False: self._populate_hdris(keep_selection=True))
        self.hdri_blur_cb.toggled.connect(self.set_env_blur)
        self.shadows_cb.toggled.connect(self.set_shadows_enabled)
        self.smooth_normals_cb.toggled.connect(self.set_smooth_normals)
        self.show_grid_cb.toggled.connect(self.set_show_grid)
        self.light_int_slider.valueChanged.connect(self._on_light_int_changed)
        self.light_rot_slider.valueChanged.connect(self._on_light_rot_changed)

    def _build_lighting_sidebar(self, parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setObjectName("controlPanel")
        panel.setFixedWidth(236)
        panel.setStyleSheet(
            "QFrame#controlPanel { border-left: 1px solid #262932; border-right: none; }"
        )

        s_layout = QVBoxLayout(panel)
        s_layout.setContentsMargins(14, 14, 14, 14)
        s_layout.setSpacing(10)

        hdr = QLabel("LIGHTING & HDRI", panel)
        hdr.setObjectName("viewportTitle")
        s_layout.addWidget(hdr)

        env_lbl = QLabel("ENVIRONMENT", panel)
        env_lbl.setObjectName("sectionLabel")
        s_layout.addWidget(env_lbl)

        hdri_row = QHBoxLayout()
        hdri_row.setContentsMargins(0, 0, 0, 0)
        hdri_row.setSpacing(6)
        self.hdri_dropdown = QComboBox(panel)
        self.hdri_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hdri_dropdown.setToolTip(
            "Choose a built-in HDR environment or any .hdr / .exr / .png / .jpg placed in assets/hdris/."
        )
        hdri_row.addWidget(self.hdri_dropdown, stretch=1)

        self.hdri_add_btn = QPushButton("+", panel)
        self.hdri_add_btn.setProperty("variant", "secondary")
        self.hdri_add_btn.setFixedWidth(28)
        self.hdri_add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hdri_add_btn.setToolTip("Import an HDRI (.hdr / .exr / .png / .jpg) into assets/hdris/")
        hdri_row.addWidget(self.hdri_add_btn)

        self.hdri_refresh_btn = QPushButton("↻", panel)
        self.hdri_refresh_btn.setProperty("variant", "secondary")
        self.hdri_refresh_btn.setFixedWidth(28)
        self.hdri_refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hdri_refresh_btn.setToolTip("Refresh HDRIs from assets/hdris/")
        hdri_row.addWidget(self.hdri_refresh_btn)
        s_layout.addLayout(hdri_row)

        self.hdri_blur_cb = QCheckBox("Blur Background", panel)
        self.hdri_blur_cb.setChecked(True)
        self.hdri_blur_cb.setToolTip(
            "Softly blur the HDRI background so it doesn't distract from the 3D asset (uncheck for sharp 360° backdrop)."
        )
        s_layout.addWidget(self.hdri_blur_cb)

        self.shadows_cb = QCheckBox("Cast Shadows", panel)
        self.shadows_cb.setChecked(True)
        self.shadows_cb.setToolTip(
            "Enable real-time soft PCF shadow mapping, ground contact shadow, and height-map parallax self-shadowing."
        )
        s_layout.addWidget(self.shadows_cb)

        self.smooth_normals_cb = QCheckBox("Smooth Normals", panel)
        self.smooth_normals_cb.setChecked(True)
        self.smooth_normals_cb.setToolTip(
            "Auto-Smooth (60°) vertex normals across UV seams to eliminate faceted polygons (uncheck for raw mesh normals)."
        )
        s_layout.addWidget(self.smooth_normals_cb)

        self.show_grid_cb = QCheckBox("Show 3D Grid", panel)
        self.show_grid_cb.setChecked(True)
        self.show_grid_cb.setToolTip("Show or hide the studio floor grid and origin axes.")
        s_layout.addWidget(self.show_grid_cb)

        int_header = QHBoxLayout()
        int_header.setContentsMargins(0, 4, 0, 0)
        int_lbl = QLabel("INTENSITY", panel)
        int_lbl.setObjectName("sectionLabel")
        int_header.addWidget(int_lbl)
        int_header.addStretch()
        self.light_int_val = QLabel("100%", panel)
        self.light_int_val.setObjectName("panelSubtitle")
        int_header.addWidget(self.light_int_val)
        s_layout.addLayout(int_header)

        self.light_int_slider = QSlider(Qt.Orientation.Horizontal, panel)
        self.light_int_slider.setRange(10, 300)
        self.light_int_slider.setValue(100)
        self.light_int_slider.setToolTip("Control HDRI / studio lighting brightness (10%–300%).")
        s_layout.addWidget(self.light_int_slider)

        rot_header = QHBoxLayout()
        rot_header.setContentsMargins(0, 4, 0, 0)
        rot_lbl = QLabel("ROTATION", panel)
        rot_lbl.setObjectName("sectionLabel")
        rot_header.addWidget(rot_lbl)
        rot_header.addStretch()
        self.light_rot_val = QLabel("0°", panel)
        self.light_rot_val.setObjectName("panelSubtitle")
        rot_header.addWidget(self.light_rot_val)
        s_layout.addLayout(rot_header)

        self.light_rot_slider = QSlider(Qt.Orientation.Horizontal, panel)
        self.light_rot_slider.setRange(0, 360)
        self.light_rot_slider.setValue(0)
        self.light_rot_slider.setToolTip("Rotate the HDRI environment & studio lights around the 3D asset.")
        s_layout.addWidget(self.light_rot_slider)

        hint = QLabel("Drop .hdr files into\nassets/hdris/ and click ↻", panel)
        hint.setObjectName("panelSubtitle")
        hint.setWordWrap(True)
        s_layout.addSpacing(8)
        s_layout.addWidget(hint)
        s_layout.addStretch(1)
        return panel

    def _populate_hdris(self, keep_selection: bool = False) -> None:
        prev_data = self.hdri_dropdown.currentData() if keep_selection else None
        self.hdri_dropdown.blockSignals(True)
        self.hdri_dropdown.clear()
        for label, key in BUILTIN_HDRI_PRESETS:
            self.hdri_dropdown.addItem(label, userData=key)
        for path in list_user_hdris():
            display = path.stem.replace("_", " ").replace("-", " ").title()
            self.hdri_dropdown.addItem(f"{display} ({path.suffix.lower()})", userData=str(path))
        if prev_data is not None:
            idx = self.hdri_dropdown.findData(prev_data)
            if idx >= 0:
                self.hdri_dropdown.setCurrentIndex(idx)
        self.hdri_dropdown.blockSignals(False)

    def _on_hdri_changed(self, _idx: int = 0) -> None:
        key = str(self.hdri_dropdown.currentData() or "builtin:default")
        if key == "builtin:default":
            self.set_environment_map(None)
            return

        hdr = self._hdri_cache.get(key)
        if hdr is None:
            try:
                if key.startswith("builtin:"):
                    hdr = make_procedural_hdri(key.split(":", 1)[1])
                else:
                    hdr = load_hdri_rgb32(Path(key))
                self._hdri_cache[key] = hdr
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "HDRI Load Failed", f"Could not load HDRI:\n{exc}")
                self.set_environment_map(None)
                return
        self.set_environment_map(hdr)

    def _on_import_hdri_clicked(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Import Equirectangular HDRI",
            "",
            "HDRI & Images (*.hdr *.exr *.png *.jpg *.jpeg *.webp *.tif *.tiff)",
        )
        if not selected:
            return
        src = Path(selected)
        HDRIS_DIR.mkdir(parents=True, exist_ok=True)
        dest = HDRIS_DIR / src.name
        try:
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Import Failed", f"Could not copy HDRI into assets/hdris/:\n{exc}")
            return
        self._hdri_cache.pop(str(dest), None)
        self._populate_hdris(keep_selection=False)
        idx = self.hdri_dropdown.findData(str(dest))
        if idx >= 0:
            self.hdri_dropdown.setCurrentIndex(idx)

    def _on_light_int_changed(self, value: int) -> None:
        self.light_int_val.setText(f"{value}%")
        self.set_light_intensity(value / 100.0)

    def _on_light_rot_changed(self, value: int) -> None:
        self.light_rot_val.setText(f"{value}°")
        self.set_light_yaw_deg(float(value))

    def _make_tool_button(self, text: str, tooltip: str, checkable: bool = False) -> QPushButton:
        btn = QPushButton(text, self)
        btn.setProperty("variant", "viewportTool")
        btn.setToolTip(tooltip)
        btn.setCheckable(checkable)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        return btn

    def set_parallax_scale(self, scale: float) -> None:
        self.canvas.set_parallax_scale(scale)

    def set_light_yaw_deg(self, degrees: float) -> None:
        self.canvas.set_light_yaw_deg(degrees)

    def set_light_intensity(self, intensity: float) -> None:
        self.canvas.set_light_intensity(intensity)

    def set_environment_map(self, hdr_rgb32: np.ndarray | None) -> None:
        self.canvas.set_environment_map(hdr_rgb32)

    def set_env_blur(self, blurred: bool) -> None:
        self.canvas.set_env_blur(blurred)

    def set_shadows_enabled(self, enabled: bool) -> None:
        self.canvas.set_shadows_enabled(enabled)

    def set_smooth_normals(self, enabled: bool) -> None:
        self.canvas.set_smooth_normals(enabled)

    def set_show_grid(self, enabled: bool) -> None:
        self.canvas.set_show_grid(enabled)

    def set_geometry(
        self,
        vertices: np.ndarray,
        colors: np.ndarray,
        normals: np.ndarray,
        faces: np.ndarray,
        fov_x_deg: float | None = None,
        uvs: np.ndarray | None = None,
        texture_image: Image.Image | None = None,
        metallic_roughness_image: Image.Image | None = None,
        normal_image: Image.Image | None = None,
        height_image: Image.Image | None = None,
        preserve_camera: bool = False,
        wireframe_edges: np.ndarray | None = None,
    ) -> None:
        self.canvas.set_mesh_data(
            vertices,
            colors,
            normals,
            faces,
            uvs=uvs,
            texture_image=texture_image,
            metallic_roughness_image=metallic_roughness_image,
            normal_image=normal_image,
            height_image=height_image,
            preserve_camera=preserve_camera,
            wireframe_edges=wireframe_edges,
        )
        has_geo = len(vertices) > 0
        self.export_btn.setEnabled(has_geo)
        if has_geo:
            stats = f"{len(vertices):,} verts • {len(faces):,} tris"
            if texture_image is not None:
                pbr_tag = "PBR" if metallic_roughness_image is not None else "tex"
                stats += f" • {texture_image.width}×{texture_image.height} {pbr_tag}"
            if fov_x_deg is not None:
                stats += f" • FOV {fov_x_deg:.1f}°"
            self._stats_label.setText(stats)
        else:
            self._stats_label.setText("No geometry")

    def clear_geometry(self) -> None:
        self.canvas.clear_mesh()
        self.export_btn.setEnabled(False)
        self._stats_label.setText("No geometry")
