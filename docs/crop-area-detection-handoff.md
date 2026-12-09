# Codex handoff — Detect crop areas on all four edges

Implement automatic crop-area detection for digitized PAL VHS. Identify black bars and capture-noise bands along the left, right, top, and bottom edges. Return a recommended crop rectangle that preserves usable picture and burned-in subtitles. This subtask produces measurements and diagnostics only. Applying the crop and encoding are outside scope.

## VHS head-switching band

Treat VHS head-switching distortion as a primary crop target alongside black bars. Inspect both the bottom and the top on every capture. The common case is a short bottom band with horizontal tearing, displaced scanlines, or elevated noise. A rare top-edge case observed by the user appears as a short strip whose picture content shifts horizontally by different amounts on successive rows, creating a diagonal or sheared look. Include this pattern as a candidate head-switching or tracking artifact even when its brightness and texture are similar to the picture. The visual signature identifies a crop candidate. The precise cause may remain uncertain.

- Compare edge rows with neighboring rows and nearby intact picture. Look for a consistent run of horizontal offsets, a change in offset across rows, abrupt line disagreement, or increased temporal instability. Evaluate these signals across multiple columns, frames, and windows so a diagonal object in a scene or a single tracking glitch does not trigger a crop.
- Estimate the full extent of the disturbed strip up to the transition to stable picture. A black border can sit outside the distortion, and the distorted strip can contain recognizable picture. Measure the extent from the original frame edge and allow different results at the top and bottom.
- Inspect both field parities when interlacing affects the evidence. Report the observed band extent by field or section when useful. A single crop should cover the reliably recurring distortion in both fields when the boundary is well supported and subtitles permit it. Flag ambiguous or intermittent extensions and preserve usable picture where the boundary is uncertain.
- Report the candidate band location and depth separately from the recommended crop. If subtitle protection limits the crop, report the residual distortion that the crop leaves in place.

## Subtitle preservation

The attached widescreen example has a mostly black lower border with two lines of burned-in Hebrew subtitles. The first line sits over the picture. The second straddles the lower picture boundary and extends into the black border. Cropping up to the end of the active picture would slice through that second line. A row can be almost entirely black and still contain subtitle pixels that must be retained.

Estimate the **active-picture boundary** and the **subtitle-safe crop boundary** independently. A region can qualify as a black bar based on its background while still containing protected text. Detect candidate subtitle foreground in and across the estimated bar boundary using localized evidence such as contrast, grouped glyph-like components, and coherent text placement. Support short lines, punctuation, and isolated glyphs within a subtitle line. Preserve the full visible glyphs, including outlines and shadows, with a small safety margin. OCR and knowledge of Hebrew are optional.

For the bottom edge, the safe crop may remove the contiguous empty band **below** the lowest protected subtitle pixel, after allowing for the margin. With a zero-based last protected row `y`, frame height `H`, and margin `m`, the bottom crop is capped at `max(0, H - 1 - y - m)`. Apply the equivalent constraint on any edge with protected subtitle content. If a subtitle overlaps a noise band, preserve the text and report the overlap.

For a single crop applied to a video, use the most restrictive subtitle bound observed across the analyzed footage. Subtitle-free intervals can help locate the picture edge, while subtitle-bearing intervals constrain the safe crop. A sparse sample can miss intermittent text. If coverage or text evidence is inadequate to justify removing a candidate subtitle area, keep that area and report uncertainty.

## Detection and reporting

- Analyze the four edges independently. Support asymmetric borders, zero crop, and adjacent black and noisy strips. Stop at intact content when measuring inward from the frame edge.
- Sample multiple windows automatically. Downweight fades, all-black frames, tape snow, and transient tracking glitches when estimating the picture boundary. Look for persistent near-black background for bars and persistent changes in line or column statistics for noise.
- Work in original decoded pixel coordinates. Analyze before resizing, denoising, or deinterlacing. When field parity affects the estimate, inspect each field and map the boundaries back to full-frame rows.
- Report source dimensions and, per edge, the estimated active-picture inset, recommended safe crop in pixels, defect type, confidence or uncertainty, and any subtitle constraint. Report observed boundary ranges or section changes when meaningful. Distinguish a clean edge from an edge retained because evidence was insufficient. Leave encoder alignment and rounding downstream.

## Sample data and acceptance checks

Use these repository-relative fixtures:

- `data/widescreen_with_subtitles_1.png`
- `data/widescreen_with_subtitles_2.png`

Run both fixtures through the image-analysis entry point or an equivalent test harness. Overlay the estimated picture boundary and the recommended crop on each original image. In the illustrated case, verify that the detector recognizes the lower black background, reports a subtitle-safe bottom crop shallower than the picture boundary, retains the entire lower subtitle line and punctuation, and still removes empty space below the subtitle where the safety margin permits. Verify that unrelated edges remain independently detectable.

Also verify a subtitle-free border, a short intermittent subtitle line extending farther into the bar than other lines, asymmetric borders, a noise-only edge, adjacent noise and black strips, dark content without borders, and a transient tracking glitch. Use known pixel boundaries in synthetic cases and inspect overlays for representative PAL VHS clips.

### Head-switching acceptance checks

- Bottom-edge fixture with known band depth and displaced or torn scanlines. Verify that the detector measures the full distorted strip even when it contains bright picture content.
- Top-edge fixture with a short diagonal shift generated by varying horizontal displacement across successive rows. Verify that the detector localizes the top band and leaves a clean bottom edge at zero. Use known offsets for the synthetic fixture and inspect the rare real example when available.
- Include a black strip next to a head-switching band, different band depths across field parities, and a clean frame with a diagonal feature near the top. Verify that the crop covers the reliably detected distortion where subtitles permit and preserves clean diagonal content.
