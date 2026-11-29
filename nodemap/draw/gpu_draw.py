"""Provide GPU drawing helpers for the minimap overlay."""

import math
from typing import Any

import blf
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from ..core.constants import BLF_SHADOW_OUTLINE
from ..core.theme import _compute_outline_color, _srgb_to_linear

GPUStageInterfaceInfo = gpu.types.GPUStageInterfaceInfo
GPUShaderCreateInfo = gpu.types.GPUShaderCreateInfo

_FILL_SDF_SHADER: gpu.types.GPUShader | None = None
_FILL_SDF_VARYING_SHADER: gpu.types.GPUShader | None = None
_FILL_SDF_HOLE_SHADER: gpu.types.GPUShader | None = None
_FILL_SDF_CLIP_SHADER: gpu.types.GPUShader | None = None
_FILL_SDF_LINEAR_SHADER: gpu.types.GPUShader | None = None
_FILL_SDF_VIGNETTE_SHADER: gpu.types.GPUShader | None = None
_BORDER_SDF_SHADER: gpu.types.GPUShader | None = None
_BORDER_SDF_VARYING_SIDES_SHADER: gpu.types.GPUShader | None = None
_PILL_SHADER: gpu.types.GPUShader | None = None
_PILL_BORDER_SHADER: gpu.types.GPUShader | None = None
_BATCH_PILL_SHADER: gpu.types.GPUShader | None = None
_BATCH_RECT_SHADER: gpu.types.GPUShader | None = None
_BATCH_RECT_BORDER_SHADER: gpu.types.GPUShader | None = None
_BATCH_NOODLE_SHADER: gpu.types.GPUShader | None = None
_BATCH_POLY_SHADER: gpu.types.GPUShader | None = None
_BATCH_ICON_SHADER: gpu.types.GPUShader | None = None
_TINTED_IMAGE_SHADER: gpu.types.GPUShader | None = None
_LINE_STRIP_SHADER: gpu.types.GPUShader | None = None

_BATCH_CACHE: dict[tuple, Any] = {}

_FILL_VERT_SRC = """
void main() {
    vUv = uv;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_FILL_FRAG_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float dist = sdRoundRect(vUv, halfSize, radius);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_FILL_FRAG_LINEAR_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float t = clamp(vUv.y / halfSize.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 colorMix = mix(colorBottom.rgb, colorTop.rgb, t);
    float dist = sdRoundRect(vUv, halfSize, radius);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(colorMix, mix(colorBottom.a, colorTop.a, t) * alpha);
}
"""

_FILL_FRAG_VIGNETTE_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float t = clamp(length(vUv) / max(halfSize.x, halfSize.y), 0.0, 1.0);
    vec3 colorMix = mix(colorCenter.rgb, colorEdge.rgb, t);
    float dist = sdRoundRect(vUv, halfSize, radius);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(colorMix, mix(colorCenter.a, colorEdge.a, t) * alpha);
}
"""

_FILL_FRAG_VARYING_SRC = """
float sdRoundRectVarying(vec2 p, vec2 b, vec4 r) {
    float radius = mix(
        mix(r.w, r.z, step(0.0, p.x)),
        mix(r.x, r.y, step(0.0, p.x)),
        step(0.0, p.y)
    );
    vec2 q = abs(p) - b + radius;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - radius;
}
void main() {
    float dist = sdRoundRectVarying(vUv, halfSize, radii);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_FILL_FRAG_HOLE_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float outerDist = sdRoundRect(vUv, outerData.xy, outerData.z);
    float innerDist = sdRoundRect(vUv - innerOffset, innerHalfSize, outerData.w);
    float dist = max(outerDist, -innerDist);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_FILL_FRAG_CLIP_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float fillDist = sdRoundRect(vUv, sizeData.xy, sizeData.z);
    float clipDist = sdRoundRect(vUv - clipData.xy, clipData.zw, sizeData.w);
    float dist = max(fillDist, clipDist);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_BORDER_FRAG_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float bw = min(lineWidth, min(halfSize.x, halfSize.y));
    float r2 = max(0.0, radius - bw);
    float outer = sdRoundRect(vUv, halfSize, radius);
    float inner = sdRoundRect(vUv, halfSize - bw, r2);
    float dist = max(outer, -inner);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_BORDER_FRAG_VARYING_SIDES_SRC = """
float sdRoundRectVarying(vec2 p, vec2 b, vec4 r) {
    float radius = mix(
        mix(r.w, r.z, step(0.0, p.x)),
        mix(r.x, r.y, step(0.0, p.x)),
        step(0.0, p.y)
    );
    vec2 q = abs(p) - b + radius;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - radius;
}
// Parameter names must not shadow push-constant names: the Vulkan backend in
// Blender 5.0 and earlier injects push constants as text defines, so an
// expanded parameter name corrupts the declaration into invalid syntax.
float sdRoundBoxAniso(vec2 p, vec2 bNeg, vec2 bPos, vec4 rads) {
    vec2 b = mix(bNeg, bPos, step(0.0, p));
    float radius = mix(
        mix(rads.w, rads.z, step(0.0, p.x)),
        mix(rads.x, rads.y, step(0.0, p.x)),
        step(0.0, p.y)
    );
    vec2 q = abs(p) - b + radius;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - radius;
}
void main() {
    float lineWidth = lineData.x;
    float skipLeft = lineData.y;
    float skipRight = lineData.z;
    float bw = min(lineWidth, min(halfSize.x, halfSize.y));
    vec4 innerRadii = max(vec4(0.0), radii - bw);
    // Inner extents: shrink by bw on every side except the masked vertical
    // sides, where the band collapses so no stroke is emitted there. Two
    // adjacent buttons therefore contribute a single seam line instead of
    // two coincident strokes doubling its weight.
    vec2 bNeg = vec2(halfSize.x - bw * (1.0 - skipLeft), halfSize.y - bw);
    vec2 bPos = vec2(halfSize.x - bw * (1.0 - skipRight), halfSize.y - bw);
    float outer = sdRoundRectVarying(vUv, halfSize, radii);
    float inner = sdRoundBoxAniso(vUv, bNeg, bPos, innerRadii);
    float dist = max(outer, -inner);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_PILL_FILL_VERT_SRC = """
void main() {
    vUv = uv;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_PILL_FRAG_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float r = min(halfSize.x, halfSize.y);
    float dist = sdRoundRect(vUv, halfSize, r);

    float alpha = 1.0 - smoothstep(-0.5, 0.5, dist);

    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_PILL_BORDER_FRAG_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float r = min(halfSize.x, halfSize.y);
    float bw = min(lineWidth, min(halfSize.x, halfSize.y));
    float r2 = max(0.0, r - bw);
    float outer = sdRoundRect(vUv, halfSize, r);
    float inner = sdRoundRect(vUv, halfSize - bw, r2);
    float dist = max(outer, -inner);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_BATCH_PILL_VERT_SRC = """
void main() {
    vUv = uv;
    vHalfSize = halfSize;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_BATCH_PILL_FRAG_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float r = min(vHalfSize.x, vHalfSize.y);
    float dist = sdRoundRect(vUv, vHalfSize, r);
    float alpha = 1.0 - smoothstep(-0.5, 0.5, dist);
    // Optional dash pattern: vUv.x is the corner offset from the pill center
    // and vHalfSize.x the half length, so the along-axis coordinate runs the
    // full wire length. With dashData.x <= 0 the mask stays 1 (solid).
    float dashAlpha = 1.0;
    if (dashData.x > 0.0) {
        float period = dashData.x + dashData.y;
        float along = clamp(vUv.x + vHalfSize.x, 0.0, vHalfSize.x * 2.0);
        float phase = mod(along, period);
        dashAlpha = 1.0 - smoothstep(dashData.x - 0.75, dashData.x + 0.75, phase);
    }
    fragColor = vec4(color.rgb, color.a * alpha * dashAlpha);
}
"""

_BATCH_RECT_VERT_SRC = """
void main() {
    vUv = uv;
    vHalfSize = halfSize;
    vRadius = radius;
    vColor = color;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_BATCH_RECT_FRAG_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float dist = sdRoundRect(vUv, vHalfSize, vRadius);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(vColor.rgb, vColor.a * alpha);
}
"""

_BATCH_RECT_BORDER_VERT_SRC = """
void main() {
    vUv = uv;
    vHalfSize = halfSize;
    vRadius = radius;
    vColor = color;
    vLineWidth = lineWidth;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_BATCH_RECT_BORDER_FRAG_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float bw = min(vLineWidth, min(vHalfSize.x, vHalfSize.y));
    float r2 = max(0.0, vRadius - bw);
    float outer = sdRoundRect(vUv, vHalfSize, vRadius);
    float inner = sdRoundRect(vUv, vHalfSize - bw, r2);
    float dist = max(outer, -inner);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(vColor.rgb, vColor.a * alpha);
}
"""

_BATCH_ICON_VERT_SRC = """
void main() {
    vUv = uv;
    vHalfSize = halfSize;
    vRadius = radius;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_BATCH_ICON_FRAG_SRC = """
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}
void main() {
    float dist = sdRoundRect(vUv, vHalfSize, vRadius);
    float alpha = 1.0 - smoothstep(0.0, 1.0, dist);
    fragColor = vec4(color.rgb, color.a * alpha);
}
"""

_TINTED_IMAGE_VERT_SRC = """
void main() {
    vUv = uv;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_TINTED_IMAGE_FRAG_SRC = """
void main() {
    float icon_alpha = texture(image, vUv).a;
    fragColor = vec4(color.rgb, color.a * icon_alpha);
}
"""

_BATCH_NOODLE_VERT_SRC = """
void main() {
    vT = uv.x;
    vPos = pos.xy;
    vSegA = segA;
    vSegB = segB;
    vArc = arc;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_LINE_STRIP_VERT_SRC = """
void main() {
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_LINE_STRIP_FRAG_SRC = """
void main() {
    fragColor = color;
}
"""

_BATCH_NOODLE_FRAG_SRC = """
void main() {
    // Per-quad capsule: the fragment measures distance to the quad's own chord
    // (segA->segB), interpolated by the along-chord fraction vT. Each rect is a
    // true spatial capsule around a chord that sits on the curve, so no curve
    // parameter matching is needed and the tube stays continuous across
    // segments. Adaptive subdivision keeps every chord within the AA band.
    float u = clamp(vT, 0.0, 1.0);
    vec2 q = mix(vSegA, vSegB, u);
    float d = length(vPos - q);
    float sd = d - halfThick;
    float alpha = 1.0 - smoothstep(-0.5, 0.5, sd);
    // Optional dash pattern: vArc is the cumulative arc length along the
    // curve, so the phase follows exact arc-length windows and stays
    // continuous across chord boundaries. With dashData.x <= 0 the mask
    // stays 1 (solid) and no per-dash geometry is needed.
    float dashAlpha = 1.0;
    if (dashData.x > 0.0) {
        float period = dashData.x + dashData.y;
        float phase = mod(vArc, period);
        dashAlpha = 1.0 - smoothstep(dashData.x - 0.75, dashData.x + 0.75, phase);
    }
    fragColor = vec4(color.rgb, color.a * alpha * dashAlpha);
}
"""

_BATCH_POLY_VERT_SRC = """
void main() {
    vColor = color;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_BATCH_POLY_FRAG_SRC = """
void main() {
    fragColor = vColor;
}
"""


def _get_sdf_fill_shader() -> gpu.types.GPUShader:
    global _FILL_SDF_SHADER
    if _FILL_SDF_SHADER is None:
        vert_out = GPUStageInterfaceInfo("fill_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC2", "halfSize")
        info.push_constant("FLOAT", "radius")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_FILL_VERT_SRC)
        info.fragment_source(_FILL_FRAG_SRC)
        _FILL_SDF_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _FILL_SDF_SHADER


def _get_sdf_fill_varying_shader() -> gpu.types.GPUShader:
    global _FILL_SDF_VARYING_SHADER
    if _FILL_SDF_VARYING_SHADER is None:
        vert_out = GPUStageInterfaceInfo("fill_varying_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC2", "halfSize")
        info.push_constant("VEC4", "radii")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_FILL_VERT_SRC)
        info.fragment_source(_FILL_FRAG_VARYING_SRC)
        _FILL_SDF_VARYING_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _FILL_SDF_VARYING_SHADER


def _get_sdf_fill_hole_shader() -> gpu.types.GPUShader:
    global _FILL_SDF_HOLE_SHADER
    if _FILL_SDF_HOLE_SHADER is None:
        vert_out = GPUStageInterfaceInfo("fill_hole_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC4", "outerData")
        info.push_constant("VEC2", "innerOffset")
        info.push_constant("VEC2", "innerHalfSize")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_FILL_VERT_SRC)
        info.fragment_source(_FILL_FRAG_HOLE_SRC)
        _FILL_SDF_HOLE_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _FILL_SDF_HOLE_SHADER


def _get_sdf_fill_clip_shader() -> gpu.types.GPUShader:
    global _FILL_SDF_CLIP_SHADER
    if _FILL_SDF_CLIP_SHADER is None:
        vert_out = GPUStageInterfaceInfo("fill_clip_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC4", "sizeData")
        info.push_constant("VEC4", "clipData")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_FILL_VERT_SRC)
        info.fragment_source(_FILL_FRAG_CLIP_SRC)
        _FILL_SDF_CLIP_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _FILL_SDF_CLIP_SHADER


def _get_sdf_linear_shader() -> gpu.types.GPUShader:
    global _FILL_SDF_LINEAR_SHADER
    if _FILL_SDF_LINEAR_SHADER is None:
        vert_out = GPUStageInterfaceInfo("fill_linear_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "colorTop")
        info.push_constant("VEC4", "colorBottom")
        info.push_constant("VEC2", "halfSize")
        info.push_constant("FLOAT", "radius")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_FILL_VERT_SRC)
        info.fragment_source(_FILL_FRAG_LINEAR_SRC)
        _FILL_SDF_LINEAR_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _FILL_SDF_LINEAR_SHADER


def _get_sdf_vignette_shader() -> gpu.types.GPUShader:
    global _FILL_SDF_VIGNETTE_SHADER
    if _FILL_SDF_VIGNETTE_SHADER is None:
        vert_out = GPUStageInterfaceInfo("fill_vignette_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "colorCenter")
        info.push_constant("VEC4", "colorEdge")
        info.push_constant("VEC2", "halfSize")
        info.push_constant("FLOAT", "radius")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_FILL_VERT_SRC)
        info.fragment_source(_FILL_FRAG_VIGNETTE_SRC)
        _FILL_SDF_VIGNETTE_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _FILL_SDF_VIGNETTE_SHADER


def _get_sdf_border_shader() -> gpu.types.GPUShader:
    global _BORDER_SDF_SHADER
    if _BORDER_SDF_SHADER is None:
        vert_out = GPUStageInterfaceInfo("border_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC2", "halfSize")
        info.push_constant("FLOAT", "radius")
        info.push_constant("FLOAT", "lineWidth")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_FILL_VERT_SRC)
        info.fragment_source(_BORDER_FRAG_SRC)
        _BORDER_SDF_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _BORDER_SDF_SHADER


def _get_sdf_border_varying_sides_shader() -> gpu.types.GPUShader:
    """Return a border SDF shader that suppresses the vertical stroke on masked sides."""
    global _BORDER_SDF_VARYING_SIDES_SHADER
    if _BORDER_SDF_VARYING_SIDES_SHADER is None:
        vert_out = GPUStageInterfaceInfo("border_varying_sides_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC2", "halfSize")
        info.push_constant("VEC4", "radii")
        info.push_constant("VEC4", "lineData")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_FILL_VERT_SRC)
        info.fragment_source(_BORDER_FRAG_VARYING_SIDES_SRC)
        _BORDER_SDF_VARYING_SIDES_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _BORDER_SDF_VARYING_SIDES_SHADER


def _get_line_strip_shader() -> gpu.types.GPUShader:
    """Return the cached flat-color line-strip shader."""
    global _LINE_STRIP_SHADER
    if _LINE_STRIP_SHADER is None:
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.vertex_in(0, "VEC3", "pos")
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_LINE_STRIP_VERT_SRC)
        info.fragment_source(_LINE_STRIP_FRAG_SRC)
        _LINE_STRIP_SHADER = gpu.shader.create_from_info(info)
        del info
    return _LINE_STRIP_SHADER


def _get_pill_shader() -> gpu.types.GPUShader:
    global _PILL_SHADER
    if _PILL_SHADER is None:
        vert_out = GPUStageInterfaceInfo("pill_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC2", "halfSize")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_PILL_FILL_VERT_SRC)
        info.fragment_source(_PILL_FRAG_SRC)
        _PILL_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _PILL_SHADER


def _get_pill_border_shader() -> gpu.types.GPUShader:
    global _PILL_BORDER_SHADER
    if _PILL_BORDER_SHADER is None:
        vert_out = GPUStageInterfaceInfo("pill_border_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC2", "halfSize")
        info.push_constant("FLOAT", "lineWidth")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_PILL_FILL_VERT_SRC)
        info.fragment_source(_PILL_BORDER_FRAG_SRC)
        _PILL_BORDER_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _PILL_BORDER_SHADER


def _get_batch_pill_shader() -> gpu.types.GPUShader:
    """Return a pill SDF shader that takes *halfSize* as a per-vertex attribute."""
    global _BATCH_PILL_SHADER
    if _BATCH_PILL_SHADER is None:
        vert_out = GPUStageInterfaceInfo("batch_pill_iface")
        vert_out.smooth("VEC2", "vUv")
        vert_out.smooth("VEC2", "vHalfSize")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("VEC2", "dashData")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_in(2, "VEC2", "halfSize")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_BATCH_PILL_VERT_SRC)
        info.fragment_source(_BATCH_PILL_FRAG_SRC)
        _BATCH_PILL_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _BATCH_PILL_SHADER


def _get_batch_rect_shader() -> gpu.types.GPUShader:
    """Return a batched rounded-rectangle background fill shader."""
    global _BATCH_RECT_SHADER
    if _BATCH_RECT_SHADER is None:
        vert_out = GPUStageInterfaceInfo("batch_rect_iface")
        vert_out.smooth("VEC2", "vUv")
        vert_out.smooth("VEC2", "vHalfSize")
        vert_out.smooth("FLOAT", "vRadius")
        vert_out.smooth("VEC4", "vColor")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_in(2, "VEC2", "halfSize")
        info.vertex_in(3, "FLOAT", "radius")
        info.vertex_in(4, "VEC4", "color")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_BATCH_RECT_VERT_SRC)
        info.fragment_source(_BATCH_RECT_FRAG_SRC)
        _BATCH_RECT_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _BATCH_RECT_SHADER


def _get_batch_rect_border_shader() -> gpu.types.GPUShader:
    """Return a batched rounded-rectangle border shader."""
    global _BATCH_RECT_BORDER_SHADER
    if _BATCH_RECT_BORDER_SHADER is None:
        vert_out = GPUStageInterfaceInfo("batch_rect_border_iface")
        vert_out.smooth("VEC2", "vUv")
        vert_out.smooth("VEC2", "vHalfSize")
        vert_out.smooth("FLOAT", "vRadius")
        vert_out.smooth("VEC4", "vColor")
        vert_out.smooth("FLOAT", "vLineWidth")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_in(2, "VEC2", "halfSize")
        info.vertex_in(3, "FLOAT", "radius")
        info.vertex_in(4, "VEC4", "color")
        info.vertex_in(5, "FLOAT", "lineWidth")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_BATCH_RECT_BORDER_VERT_SRC)
        info.fragment_source(_BATCH_RECT_BORDER_FRAG_SRC)
        _BATCH_RECT_BORDER_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _BATCH_RECT_BORDER_SHADER


def _get_batch_icon_shader() -> gpu.types.GPUShader:
    """Return a batched rounded-rect shader with a uniform (per-draw) color."""
    global _BATCH_ICON_SHADER
    if _BATCH_ICON_SHADER is None:
        vert_out = GPUStageInterfaceInfo("batch_icon_iface")
        vert_out.smooth("VEC2", "vUv")
        vert_out.smooth("VEC2", "vHalfSize")
        vert_out.smooth("FLOAT", "vRadius")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_in(2, "VEC2", "halfSize")
        info.vertex_in(3, "FLOAT", "radius")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_BATCH_ICON_VERT_SRC)
        info.fragment_source(_BATCH_ICON_FRAG_SRC)
        _BATCH_ICON_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _BATCH_ICON_SHADER


def _get_tinted_image_shader() -> gpu.types.GPUShader:
    """Return a texture-sampling shader that tints white-alpha icons with a uniform color."""
    global _TINTED_IMAGE_SHADER
    if _TINTED_IMAGE_SHADER is None:
        vert_out = GPUStageInterfaceInfo("tinted_image_iface")
        vert_out.smooth("VEC2", "vUv")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.sampler(0, "FLOAT_2D", "image")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_TINTED_IMAGE_VERT_SRC)
        info.fragment_source(_TINTED_IMAGE_FRAG_SRC)
        _TINTED_IMAGE_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _TINTED_IMAGE_SHADER


def _get_batch_noodle_shader() -> gpu.types.GPUShader:
    """Return a batched curved noodle shader that measures distance to each quad's chord."""

    global _BATCH_NOODLE_SHADER
    if _BATCH_NOODLE_SHADER is None:
        vert_out = GPUStageInterfaceInfo("batch_noodle_iface")
        vert_out.smooth("FLOAT", "vT")
        vert_out.smooth("VEC2", "vPos")
        vert_out.smooth("VEC2", "vSegA")
        vert_out.smooth("VEC2", "vSegB")
        vert_out.smooth("FLOAT", "vArc")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("FLOAT", "halfThick")
        info.push_constant("VEC2", "dashData")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_in(2, "VEC2", "segA")
        info.vertex_in(3, "VEC2", "segB")
        info.vertex_in(4, "FLOAT", "arc")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_BATCH_NOODLE_VERT_SRC)
        info.fragment_source(_BATCH_NOODLE_FRAG_SRC)
        _BATCH_NOODLE_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _BATCH_NOODLE_SHADER


def _get_batch_poly_shader() -> gpu.types.GPUShader:
    """Return a flat-color polygon shader (pos + color, no SDF)."""
    global _BATCH_POLY_SHADER
    if _BATCH_POLY_SHADER is None:
        vert_out = GPUStageInterfaceInfo("batch_poly_iface")
        vert_out.smooth("VEC4", "vColor")
        info = GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC4", "color")
        info.vertex_out(vert_out)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_BATCH_POLY_VERT_SRC)
        info.fragment_source(_BATCH_POLY_FRAG_SRC)
        _BATCH_POLY_SHADER = gpu.shader.create_from_info(info)
        del vert_out, info
    return _BATCH_POLY_SHADER


def _get_cached_quad_batch(
    shader: gpu.types.GPUShader, w: float, h: float, pad: float = 2.0, pad_uv: bool = False
) -> Any:
    """Return a cached ``batch_for_shader`` for a rounded-rect quad.

    The batch geometry is a quad spanning the rectangle plus *pad* pixels of
    anti-aliasing slack on every side.  The quad is centred at the origin so
    callers translate it with the ModelViewProjectionMatrix.  Uniforms
    (``color``, ``halfSize``, ``radius``, …) are set per draw call and do
    not affect the batch geometry.  When *pad_uv* is true the UVs stretch by
    the same *pad* so the anti-aliasing band sits centred on the SDF edge
    (pills, which use a symmetric ``smoothstep(-0.5, 0.5)`` coverage).
    """
    key = (shader, w, h, pad, pad_uv)
    if key not in _BATCH_CACHE:
        # Cap cache size: UI chrome rects have a bounded set of sizes, but
        # animations and user-driven resize can pan through many values.
        if len(_BATCH_CACHE) >= 256:
            _BATCH_CACHE.clear()
        half_w, half_h = w / 2, h / 2
        cw, ch = half_w + pad, half_h + pad
        if pad_uv:
            uv_w, uv_h = cw, ch
        else:
            uv_w, uv_h = half_w, half_h
        data = {
            "pos": [(-cw, -ch, 0.0), (cw, -ch, 0.0), (cw, ch, 0.0), (-cw, ch, 0.0)],
            "uv": [(-uv_w, -uv_h), (uv_w, -uv_h), (uv_w, uv_h), (-uv_w, uv_h)],
        }
        _BATCH_CACHE[key] = batch_for_shader(shader, "TRIS", data, indices=((0, 1, 2), (2, 3, 0)))
    return _BATCH_CACHE[key]


def _build_pill_batch(
    wires: list[tuple[float, float, float, float]],
    thickness: float,
) -> tuple[Any, Any]:
    """Bake pill-shaped wires into a GPU batch and return ``(shader, batch)``.

    Return None for both when *wires* is empty. The color remains a draw-time
    uniform so one batch per distinct color suffices.
    """
    if not wires:
        return None, None

    shader = _get_batch_pill_shader()
    aa_pad = 2.0
    half_thickness = thickness / 2

    all_pos: list[tuple[float, float, float]] = []
    all_uv: list[tuple[float, float]] = []
    all_half_size: list[tuple[float, float]] = []
    indices: list[tuple[int, int, int]] = []
    base_vert = 0

    for seg_x, seg_y, length, angle in wires:
        half_length = length / 2
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)

        corner_x0 = -half_length - aa_pad
        corner_y0 = -half_thickness - aa_pad
        corner_x1 = half_length + aa_pad
        corner_y1 = half_thickness + aa_pad

        all_pos.extend(
            [
                (
                    seg_x + corner_x0 * cos_angle - corner_y0 * sin_angle,
                    seg_y + corner_x0 * sin_angle + corner_y0 * cos_angle,
                    0.0,
                ),
                (
                    seg_x + corner_x1 * cos_angle - corner_y0 * sin_angle,
                    seg_y + corner_x1 * sin_angle + corner_y0 * cos_angle,
                    0.0,
                ),
                (
                    seg_x + corner_x1 * cos_angle - corner_y1 * sin_angle,
                    seg_y + corner_x1 * sin_angle + corner_y1 * cos_angle,
                    0.0,
                ),
                (
                    seg_x + corner_x0 * cos_angle - corner_y1 * sin_angle,
                    seg_y + corner_x0 * sin_angle + corner_y1 * cos_angle,
                    0.0,
                ),
            ]
        )

        all_uv.extend(
            [
                (corner_x0, corner_y0),
                (corner_x1, corner_y0),
                (corner_x1, corner_y1),
                (corner_x0, corner_y1),
            ]
        )

        all_half_size.extend([(half_length, half_thickness)] * 4)

        base = base_vert
        indices.append((base, base + 1, base + 2))
        indices.append((base + 2, base + 3, base))
        base_vert += 4

    batch = batch_for_shader(
        shader,
        "TRIS",
        {"pos": all_pos, "uv": all_uv, "halfSize": all_half_size},
        indices=indices,
    )
    return shader, batch


def _build_noodle_batch(
    wires: list[tuple[float, float, float, float, float, float, float, float]],
    half_thick: float,
) -> tuple[Any, Any]:
    """Bake curved noodle wires as capsule quads and return ``(shader, batch)``.

    Each *wire* is ``(p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y)`` in baked space
    defining a cubic Bezier with horizontal handles. The curve is uniformly
    subdivided into ``n`` chords (no adaptive refinement) and each chord emits
    a capsule rectangle whose fragment measures distance to that chord. Round
    end caps are emitted as endpoint squares.

    Every quad carries the cumulative arc length at its chord start in the
    ``arc`` attribute, so the fragment shader can mask a dash pattern along
    exact arc-length windows without baking per-dash geometry.
    """

    if not wires:
        return None, None

    shader = _get_batch_noodle_shader()
    pad = 2.0
    lateral = half_thick + pad

    all_pos: list[tuple[float, float, float]] = []
    all_uv: list[tuple[float, float]] = []
    all_segA: list[tuple[float, float]] = []
    all_segB: list[tuple[float, float]] = []
    all_arc: list[float] = []

    indices: list[tuple[int, int, int]] = []
    base_vert = 0
    hypot = math.hypot

    for p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y in wires:
        seg_len_01 = hypot(p1x - p0x, p1y - p0y)
        seg_len_12 = hypot(p2x - p1x, p2y - p1y)
        seg_len_23 = hypot(p3x - p2x, p3y - p2y)
        est_length = seg_len_01 + seg_len_12 + seg_len_23
        n = int(est_length / 14.0) + 2
        if n < 2:
            n = 2
        elif n > 10:
            n = 10
        inv_n = 1.0 / n

        # Sample the Bezier uniformly
        centers: list[tuple[float, float]] = [None] * (n + 1)  # type: ignore[list-item]
        for s in range(n + 1):
            t = s * inv_n
            omt = 1.0 - t
            omt2 = omt * omt
            t2 = t * t
            omt3 = omt2 * omt
            t3 = t2 * t
            x = omt3 * p0x + 3.0 * omt2 * t * p1x + 3.0 * omt * t2 * p2x + t3 * p3x
            y = omt3 * p0y + 3.0 * omt2 * t * p1y + 3.0 * omt * t2 * p2y + t3 * p3y
            centers[s] = (x, y)

        # Cumulative arc length along the chord polyline; vArc interpolates it
        # per quad so the dash phase follows exact arc length across segments.
        cum: list[float] = [0.0] * (n + 1)
        for ci in range(n):
            ax_c, ay_c = centers[ci]
            bx_c, by_c = centers[ci + 1]
            cum[ci + 1] = cum[ci] + hypot(bx_c - ax_c, by_c - ay_c)

        # First chord direction for end-cap orientation.
        dx0 = centers[1][0] - centers[0][0]
        dy0 = centers[1][1] - centers[0][1]
        d0 = hypot(dx0, dy0)
        if d0 > 1e-9:
            chord_dir_x, chord_dir_y = dx0 / d0, dy0 / d0
        else:
            chord_dir_x, chord_dir_y = 1.0, 0.0
        chord_dir_nx, chord_dir_ny = -chord_dir_y, chord_dir_x

        def _emit_cap(cap_x: float, cap_y: float, cap_arc: float) -> None:
            nonlocal base_vert
            base = base_vert
            all_pos.append((cap_x + chord_dir_x * lateral, cap_y + chord_dir_y * lateral, 0.0))
            all_pos.append((cap_x + chord_dir_nx * lateral, cap_y + chord_dir_ny * lateral, 0.0))
            all_pos.append((cap_x - chord_dir_x * lateral, cap_y - chord_dir_y * lateral, 0.0))
            all_pos.append((cap_x - chord_dir_nx * lateral, cap_y - chord_dir_ny * lateral, 0.0))
            all_uv.extend([(0.0, 0.0)] * 4)
            all_segA.extend([(cap_x, cap_y)] * 4)
            all_segB.extend([(cap_x, cap_y)] * 4)
            all_arc.extend([cap_arc] * 4)
            indices.append((base, base + 1, base + 2))
            indices.append((base + 2, base + 3, base))
            base_vert += 4

        _emit_cap(centers[0][0], centers[0][1], cum[0])

        # Interior quads
        chord_extend = 0.01
        prev_nx, prev_ny = 0.0, 1.0
        for chord_index in range(n):
            ax_, ay_ = centers[chord_index]
            bx_, by_ = centers[chord_index + 1]
            dir_x = bx_ - ax_
            dir_y = by_ - ay_
            dir_len = hypot(dir_x, dir_y)
            if dir_len > 1e-9:
                nx = -dir_y / dir_len
                ny = dir_x / dir_len
                prev_nx, prev_ny = nx, ny
                ux, uy = dir_x / dir_len, dir_y / dir_len
            else:
                nx, ny = prev_nx, prev_ny
                ux, uy = 0.0, 0.0
            if chord_index > 0:
                ax_ -= ux * chord_extend
                ay_ -= uy * chord_extend
            if chord_index < n - 1:
                bx_ += ux * chord_extend
                by_ += uy * chord_extend
            left_x0 = ax_ + nx * lateral
            left_y0 = ay_ + ny * lateral
            right_x0 = ax_ - nx * lateral
            right_y0 = ay_ - ny * lateral
            left_x1 = bx_ + nx * lateral
            left_y1 = by_ + ny * lateral
            right_x1 = bx_ - nx * lateral
            right_y1 = by_ - ny * lateral
            arc_a = cum[chord_index]
            arc_b = cum[chord_index + 1]
            base = base_vert
            all_pos.extend(
                [
                    (left_x0, left_y0, 0.0),
                    (right_x0, right_y0, 0.0),
                    (left_x1, left_y1, 0.0),
                    (right_x1, right_y1, 0.0),
                ]
            )
            all_uv.extend([(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (1.0, 0.0)])
            all_segA.extend([(ax_, ay_)] * 4)
            all_segB.extend([(bx_, by_)] * 4)
            all_arc.extend([arc_a, arc_a, arc_b, arc_b])
            indices.append((base, base + 1, base + 2))
            indices.append((base + 2, base + 1, base + 3))
            base_vert += 4

        _emit_cap(centers[n][0], centers[n][1], cum[n])

    batch = batch_for_shader(
        shader,
        "TRIS",
        {"pos": all_pos, "uv": all_uv, "segA": all_segA, "segB": all_segB, "arc": all_arc},
        indices=indices,
    )
    return shader, batch


def _mvp() -> Any:
    """Return the current ModelViewProjectionMatrix.

    The model-view matrix is read per call because some draws run inside a
    Matrix push/rotate block (icon X patterns), so the MVP cannot be cached.
    """
    return gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()


def _translated_mvp(tx: float, ty: float, mvp: Any = None) -> Any:
    """Return the ModelViewProjectionMatrix translated by ``(tx, ty)``.

    Cached quad batches are centred at the origin; an explicit translation
    matrix positions a quad at screen ``(tx, ty)`` (the rectangle centre).
    Pass the frame's base *mvp* to skip recomputing it per rect.
    """
    base = mvp if mvp is not None else _mvp()
    return base @ Matrix.Translation((tx, ty, 0.0))


def _draw_text_with_outline(
    font_id: int, text: str, x: float, y: float, color: tuple[float, ...], size: int, with_outline: bool = True
):
    """Draw text with the 1px outline Blender uses for viewport overlay text."""
    if len(color) == 3:
        color = color + (1.0,)
    blf.size(font_id, size)
    if with_outline:
        blf.enable(font_id, blf.SHADOW)
        blf.shadow(font_id, BLF_SHADOW_OUTLINE, *_compute_outline_color(color))
        blf.shadow_offset(font_id, 0, 0)
    blf.position(font_id, x, y, 0)
    blf.color(font_id, *color)
    blf.draw(font_id, text)
    if with_outline:
        blf.disable(font_id, blf.SHADOW)


def _draw_filled_rounded_rect(x, y, width, height, radius, color, mvp: Any = None):
    if width <= 0 or height <= 0:
        return
    radius = max(0, min(radius, width / 2, height / 2))

    shader = _get_sdf_fill_shader()
    half_w, half_h = width / 2, height / 2
    batch = _get_cached_quad_batch(shader, width, height, pad=0.0)

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x + half_w, y + half_h, mvp))
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("halfSize", (half_w, half_h))
    shader.uniform_float("radius", radius)
    batch.draw(shader)


def _draw_filled_rounded_rect_linear(x, y, width, height, radius, color_top, color_bottom, mvp: Any = None):
    if width <= 0 or height <= 0:
        return
    radius = max(0, min(radius, width / 2, height / 2))

    shader = _get_sdf_linear_shader()
    half_w, half_h = width / 2, height / 2
    batch = _get_cached_quad_batch(shader, width, height, pad=0.0)

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x + half_w, y + half_h, mvp))
    shader.uniform_float("colorTop", _srgb_to_linear(color_top))
    shader.uniform_float("colorBottom", _srgb_to_linear(color_bottom))
    shader.uniform_float("halfSize", (half_w, half_h))
    shader.uniform_float("radius", radius)
    batch.draw(shader)


def _draw_filled_rounded_rect_vignette(x, y, width, height, radius, color_center, color_edge, mvp: Any = None):
    if width <= 0 or height <= 0:
        return
    radius = max(0, min(radius, width / 2, height / 2))

    shader = _get_sdf_vignette_shader()
    half_w, half_h = width / 2, height / 2
    batch = _get_cached_quad_batch(shader, width, height, pad=0.0)

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x + half_w, y + half_h, mvp))
    shader.uniform_float("colorCenter", _srgb_to_linear(color_center))
    shader.uniform_float("colorEdge", _srgb_to_linear(color_edge))
    shader.uniform_float("halfSize", (half_w, half_h))
    shader.uniform_float("radius", radius)
    batch.draw(shader)


def _draw_filled_quad(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
    color,
) -> None:
    """Draw a solid filled quadrilateral with straight edges."""
    shader = _get_sdf_fill_shader()
    vertices = (
        (p1[0], p1[1], 0.0),
        (p2[0], p2[1], 0.0),
        (p3[0], p3[1], 0.0),
        (p4[0], p4[1], 0.0),
    )
    # A constant local UV keeps the SDF coverage at full alpha across the quad.
    uvs = ((0.0, 0.0),) * 4
    batch = batch_for_shader(shader, "TRIS", {"pos": vertices, "uv": uvs}, indices=((0, 1, 2), (2, 3, 0)))

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _mvp())
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("halfSize", (1.0, 1.0))
    shader.uniform_float("radius", 0.0)
    batch.draw(shader)


def _draw_line_strip(
    points: list[tuple[float, float, float]],
    color,
    line_width: float = 1.0,
    mvp: Any = None,
) -> None:
    """Draw a polyline as one ``LINE_STRIP`` batch with a flat color.

    Pass five points (first corner repeated) to stroke a closed rectangle.
    """
    if len(points) < 2:
        return
    shader = _get_line_strip_shader()
    previous_width = gpu.state.line_width_get()
    gpu.state.line_width_set(line_width)
    try:
        shader.bind()
        shader.uniform_float("ModelViewProjectionMatrix", mvp if mvp is not None else _mvp())
        shader.uniform_float("color", _srgb_to_linear(color))
        batch = batch_for_shader(shader, "LINE_STRIP", {"pos": points})
        batch.draw(shader)
    finally:
        gpu.state.line_width_set(previous_width)


def _draw_dashes(
    points: list[tuple[float, float, float]],
    dash_length: float,
    gap_length: float,
    color,
    line_width: float = 1.0,
    mvp: Any = None,
) -> None:
    """Draw a polyline as a series of dashed segments with a flat color.

    Each distinct dash renders as its own ``LINE_STRIP`` so gaps stay clean.
    To stroke a closed rectangle, pass five points: the four corners with the
    first corner repeated at the end.
    """
    if len(points) < 2:
        return
    segments: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for start, end in zip(points[:-1], points[1:]):
        edge_x = end[0] - start[0]
        edge_y = end[1] - start[1]
        length = math.sqrt(edge_x * edge_x + edge_y * edge_y)
        if length <= 0:
            continue
        ux, uy = edge_x / length, edge_y / length
        distance = 0.0
        draw = True
        while distance < length:
            step = dash_length if draw else gap_length
            next_distance = min(distance + step, length)
            if draw:
                p0 = (start[0] + ux * distance, start[1] + uy * distance, start[2])
                p1 = (start[0] + ux * next_distance, start[1] + uy * next_distance, start[2])
                segments.append((p0, p1))
            distance = next_distance
            draw = not draw
    if not segments:
        return
    shader = _get_line_strip_shader()
    previous_width = gpu.state.line_width_get()
    gpu.state.line_width_set(line_width)
    try:
        shader.bind()
        shader.uniform_float("ModelViewProjectionMatrix", mvp if mvp is not None else _mvp())
        shader.uniform_float("color", _srgb_to_linear(color))
        for p0, p1 in segments:
            batch = batch_for_shader(shader, "LINE_STRIP", {"pos": [p0, p1]})
            batch.draw(shader)
    finally:
        gpu.state.line_width_set(previous_width)


def _draw_filled_rounded_rect_varying(x, y, width, height, radii, color, mvp: Any = None):
    if width <= 0 or height <= 0:
        return
    max_r = min(width / 2, height / 2)
    radii = tuple(max(0, min(r, max_r)) for r in radii)

    shader = _get_sdf_fill_varying_shader()
    half_w, half_h = width / 2, height / 2
    batch = _get_cached_quad_batch(shader, width, height, pad=0.0)

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x + half_w, y + half_h, mvp))
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("halfSize", (half_w, half_h))
    shader.uniform_float("radii", radii)
    batch.draw(shader)


def _draw_filled_rounded_rect_with_hole(
    map_x,
    map_y,
    map_w,
    map_h,
    outer_radius,
    inner_x,
    inner_y,
    inner_w,
    inner_h,
    inner_radius,
    color,
    mvp: Any = None,
):
    if map_w <= 0 or map_h <= 0 or inner_w <= 0 or inner_h <= 0:
        return
    outer_radius = max(0, min(outer_radius, map_w / 2, map_h / 2))

    shader = _get_sdf_fill_hole_shader()
    half_w, half_h = map_w / 2, map_h / 2

    inner_off_x = (inner_x + inner_w / 2) - (map_x + map_w / 2)
    inner_off_y = (inner_y + inner_h / 2) - (map_y + map_h / 2)
    inner_half_w = inner_w / 2
    inner_half_h = inner_h / 2

    vertices = (
        (map_x, map_y, 0.0),
        (map_x + map_w, map_y, 0.0),
        (map_x + map_w, map_y + map_h, 0.0),
        (map_x, map_y + map_h, 0.0),
    )
    uvs = (
        (-half_w, -half_h),
        (half_w, -half_h),
        (half_w, half_h),
        (-half_w, half_h),
    )
    batch = batch_for_shader(shader, "TRIS", {"pos": vertices, "uv": uvs}, indices=((0, 1, 2), (2, 3, 0)))

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", mvp if mvp is not None else _mvp())
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("outerData", (half_w, half_h, outer_radius, inner_radius))
    shader.uniform_float("innerOffset", (inner_off_x, inner_off_y))
    shader.uniform_float("innerHalfSize", (inner_half_w, inner_half_h))
    batch.draw(shader)


def _draw_filled_rounded_rect_clipped(
    x, y, width, height, radius, color, clip_x, clip_y, clip_w, clip_h, clip_radius, mvp: Any = None
):
    """Draw a rounded rect fill intersected with a rounded clip region."""
    if width <= 0 or height <= 0 or clip_w <= 0 or clip_h <= 0:
        return
    radius = max(0, min(radius, width / 2, height / 2))
    clip_radius = max(0, min(clip_radius, clip_w / 2, clip_h / 2))

    shader = _get_sdf_fill_clip_shader()
    half_w, half_h = width / 2, height / 2
    center_x, center_y = x + half_w, y + half_h
    clip_half_w, clip_half_h = clip_w / 2, clip_h / 2
    off_x = (clip_x + clip_half_w) - center_x
    off_y = (clip_y + clip_half_h) - center_y

    # Pad the quad so the clip arc's AA falloff has room at shared edges
    aa_pad = 2.0
    corner_x0, corner_y0 = x - aa_pad, y - aa_pad
    corner_x1, corner_y1 = x + width + aa_pad, y + height + aa_pad

    vertices = (
        (corner_x0, corner_y0, 0.0),
        (corner_x1, corner_y0, 0.0),
        (corner_x1, corner_y1, 0.0),
        (corner_x0, corner_y1, 0.0),
    )
    uvs = (
        (corner_x0 - center_x, corner_y0 - center_y),
        (corner_x1 - center_x, corner_y0 - center_y),
        (corner_x1 - center_x, corner_y1 - center_y),
        (corner_x0 - center_x, corner_y1 - center_y),
    )
    batch = batch_for_shader(shader, "TRIS", {"pos": vertices, "uv": uvs}, indices=((0, 1, 2), (2, 3, 0)))

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", mvp if mvp is not None else _mvp())
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("sizeData", (half_w, half_h, radius, clip_radius))
    shader.uniform_float("clipData", (off_x, off_y, clip_half_w, clip_half_h))
    batch.draw(shader)


def _draw_rounded_rect_border(x, y, width, height, radius, color, line_width=1.0, mvp: Any = None):
    if width <= 0 or height <= 0:
        return
    radius = max(0, min(radius, width / 2, height / 2))

    shader = _get_sdf_border_shader()
    half_w, half_h = width / 2, height / 2
    batch = _get_cached_quad_batch(shader, width, height, pad=0.0)

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x + half_w, y + half_h, mvp))
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("halfSize", (half_w, half_h))
    shader.uniform_float("radius", radius)
    shader.uniform_float("lineWidth", line_width)
    batch.draw(shader)


def _draw_rounded_rect_border_varying_sides(
    x, y, width, height, radii, color, line_width=1.0, skip_left=False, skip_right=False, mvp: Any = None
):
    if width <= 0 or height <= 0:
        return
    max_r = min(width / 2, height / 2)
    radii = tuple(max(0, min(r, max_r)) for r in radii)

    shader = _get_sdf_border_varying_sides_shader()
    half_w, half_h = width / 2, height / 2
    batch = _get_cached_quad_batch(shader, width, height, pad=0.0)

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x + half_w, y + half_h, mvp))
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("halfSize", (half_w, half_h))
    shader.uniform_float("radii", radii)
    shader.uniform_float(
        "lineData",
        (line_width, 1.0 if skip_left else 0.0, 1.0 if skip_right else 0.0, 0.0),
    )
    batch.draw(shader)


def _draw_pill(x, y, width, height, color, mvp: Any = None):
    if width <= 0 or height <= 0:
        return

    shader = _get_pill_shader()
    half_w, half_h = width / 2, height / 2

    batch = _get_cached_quad_batch(shader, width, height, pad_uv=True)

    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x + half_w, y + half_h, mvp))
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("halfSize", (half_w, half_h))
    batch.draw(shader)


def _draw_pill_border(x, y, width, height, color, line_width=1.0):
    if width <= 0 or height <= 0:
        return

    shader = _get_pill_border_shader()
    half_w, half_h = width / 2, height / 2

    aa_pad = 2.0

    vertices = (
        (x - aa_pad, y - aa_pad, 0.0),
        (x + width + aa_pad, y - aa_pad, 0.0),
        (x + width + aa_pad, y + height + aa_pad, 0.0),
        (x - aa_pad, y + height + aa_pad, 0.0),
    )
    uvs = (
        (-half_w - aa_pad, -half_h - aa_pad),
        (half_w + aa_pad, -half_h - aa_pad),
        (half_w + aa_pad, half_h + aa_pad),
        (-half_w - aa_pad, half_h + aa_pad),
    )

    batch = batch_for_shader(shader, "TRIS", {"pos": vertices, "uv": uvs}, indices=((0, 1, 2), (2, 3, 0)))

    shader.bind()
    shader.uniform_float(
        "ModelViewProjectionMatrix",
        gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix(),
    )
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_float("halfSize", (half_w, half_h))
    shader.uniform_float("lineWidth", line_width)

    batch.draw(shader)


# ---------------------------------------------------------------------------
# Icon batch: single-draw-call glyphs for button/search icons
# ---------------------------------------------------------------------------

_ICON_BATCH_CACHE: dict[tuple, Any] = {}


def _rects_to_verts(rects: tuple) -> tuple:
    """Convert axis-aligned ``(dx, dy, w, h, r)`` rects to icon batch vertex data."""
    pos: list = []
    uv: list = []
    half_sizes: list = []
    radii: list = []
    for dx, dy, w, h, r in rects:
        hw, hh = w / 2, h / 2
        pos.extend([(dx, dy, 0.0), (dx + w, dy, 0.0), (dx + w, dy + h, 0.0), (dx, dy + h, 0.0)])
        uv.extend([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)])
        half_sizes.extend([(hw, hh)] * 4)
        radii.extend([r] * 4)
    return tuple(pos), tuple(uv), tuple(half_sizes), tuple(radii)


def _build_icon_batch(pos: tuple, uv: tuple, half_sizes: tuple, radii: tuple) -> Any:
    """Build a GPU batch from pre-computed icon vertex data (local coords)."""
    shader = _get_batch_icon_shader()
    n = len(pos) // 4
    indices: list[tuple[int, int, int]] = []
    for i in range(n):
        base = i * 4
        indices.append((base, base + 1, base + 2))
        indices.append((base + 2, base + 3, base))
    return batch_for_shader(
        shader,
        "TRIS",
        {"pos": pos, "uv": uv, "halfSize": half_sizes, "radius": radii},
        indices=indices,
    )


def _draw_icon_batch(
    cache_key: tuple,
    pos: tuple,
    uv: tuple,
    half_sizes: tuple,
    radii: tuple,
    x: float,
    y: float,
    color,
    mvp: Any = None,
) -> None:
    """Draw a cached icon batch translated to screen ``(x, y)`` with *color*."""
    if not pos:
        return
    shader = _get_batch_icon_shader()
    batch = _ICON_BATCH_CACHE.get(cache_key)
    if batch is None:
        if len(_ICON_BATCH_CACHE) >= 64:
            _ICON_BATCH_CACHE.clear()
        batch = _build_icon_batch(pos, uv, half_sizes, radii)
        _ICON_BATCH_CACHE[cache_key] = batch
    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x, y, mvp))
    shader.uniform_float("color", _srgb_to_linear(color))
    batch.draw(shader)


_TINTED_IMAGE_BATCH_CACHE: dict[float, Any] = {}


def _draw_tinted_image(x: float, y: float, draw_size: float, texture: Any, color, mvp: Any = None) -> None:
    """Draw a ``draw_size`` square icon texture with its lower-left corner at ``(x, y)``.

    The source art is white with alpha; the texture alpha masks the uniform
    *color* so theme tints match the previous vector glyphs.
    """
    if draw_size <= 0 or texture is None:
        return
    shader = _get_tinted_image_shader()
    key = round(float(draw_size), 3)
    batch = _TINTED_IMAGE_BATCH_CACHE.get(key)
    if batch is None:
        if len(_TINTED_IMAGE_BATCH_CACHE) >= 16:
            _TINTED_IMAGE_BATCH_CACHE.clear()
        half = key / 2.0
        batch = batch_for_shader(
            shader,
            "TRIS",
            {
                "pos": [(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)],
                "uv": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            },
            indices=((0, 1, 2), (2, 3, 0)),
        )
        _TINTED_IMAGE_BATCH_CACHE[key] = batch
    shader.bind()
    shader.uniform_float("ModelViewProjectionMatrix", _translated_mvp(x + key / 2.0, y + key / 2.0, mvp))
    shader.uniform_float("color", _srgb_to_linear(color))
    shader.uniform_sampler("image", texture)
    batch.draw(shader)
