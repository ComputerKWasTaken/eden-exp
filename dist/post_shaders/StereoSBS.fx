// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

texture BackBufferTex : COLOR;
sampler BackBuffer { Texture = BackBufferTex; };

texture DepthBufferTex : DEPTH;
sampler DepthBuffer { Texture = DepthBufferTex; };

uniform float Separation <
    ui_type = "slider";
    ui_label = "Separation";
    ui_tooltip = "Largest shift between the two eyes, as a fraction of the screen width. Reached by the nearest geometry.";
    ui_min = 0.0; ui_max = 0.08; ui_step = 0.001;
> = 0.02;

uniform float Convergence <
    ui_type = "slider";
    ui_label = "Convergence";
    ui_tooltip = "Closeness of the zero-parallax plane. Geometry at this closeness appears at the surface of the screen; nearer geometry pops out, farther sinks back.";
    ui_min = 0.0; ui_max = 1.0; ui_step = 0.01;
> = 0.0;

uniform float DepthCurve <
    ui_type = "slider";
    ui_label = "Depth Curve";
    ui_tooltip = "Exponent applied to the depth reading. Games place their near and far planes very differently, so raise this when depth looks bunched up at the back, lower it when everything sits in your face.";
    ui_min = 0.25; ui_max = 4.0; ui_step = 0.05;
> = 1.0;

uniform bool ReverseDepth <
    ui_type = "check";
    ui_label = "Reverse Depth";
    ui_tooltip = "Enable when a game stores its depth reversed (near geometry reads 1.0 instead of 0.0), which otherwise turns the scene inside out.";
> = false;

uniform bool SwapEyes <
    ui_type = "check";
    ui_label = "Swap Eyes";
    ui_tooltip = "Swaps the two views. The default arrangement is for cross-eye viewing; swap for parallel viewing, such as in a phone headset.";
> = false;

uniform bool DebugDepth <
    ui_type = "check";
    ui_label = "Debug: Show Depth";
    ui_tooltip = "Replaces the picture with the raw depth buffer in grayscale, so the selected depth candidate can be checked before judging the 3D. The real scene depth shows the world in shaded grey; a flat or noisy picture means the wrong buffer is selected.";
> = false;

void VS_PostProcess(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)
{
    uv = float2(float(id & 2), float((id & 1) << 1));
    pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

float4 PS_StereoSBS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
    // Each half of the output holds the full frame as seen by one eye. The
    // left half carries the right eye (and the right half the left eye) so
    // the pair fuses when viewed cross-eyed.
    float side = step(0.5, uv.x);
    float2 src_uv = float2(uv.x * 2.0 - side, uv.y);

    float raw_depth = tex2D(DepthBuffer, src_uv).r;

    if (DebugDepth)
        return float4(raw_depth, raw_depth, raw_depth, 1.0);

    float closeness = ReverseDepth ? raw_depth : 1.0 - raw_depth;
    closeness = pow(saturate(closeness), DepthCurve);

    // A depth of exactly zero is the cleared fallback texture (no depth was
    // bound) or a pixel on the near plane. Keep it at screen depth, so a
    // game without usable depth degrades to a flat duplicated image instead
    // of a shifted one.
    float disparity = raw_depth <= 0.0 ? 0.0 : (closeness - Convergence) * Separation;

    // Inverse warp: an eye view is the centre view sampled against its own
    // disparity, so near geometry shifts most and the far plane stays put.
    float eye = side < 0.5 ? 1.0 : -1.0;
    if (SwapEyes)
        eye = -eye;

    return tex2D(BackBuffer, src_uv + float2(eye * disparity, 0.0));
}

technique StereoSBS <
    ui_label = "Stereo SBS";
    ui_tooltip = "Side-by-side stereo from the game's depth buffer: the frame is reprojected per eye, giving real depth when viewed cross-eyed or in a phone headset.";
>
{
    pass
    {
        VertexShader = VS_PostProcess;
        PixelShader = PS_StereoSBS;
    }
}
