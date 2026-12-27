# 10-layer visual upgrade — screenshots

Cumulative layers, reviewable live via `?layer=N&freeze=1` (default layer 10).
Captured headless Chromium 1440x900 (mobile 375x812), browser-fallback mode.

00 baseline · 01 geometry · 02 tokens · 03 texture · 04 components ·
05 atmosphere · 06 shadows · 07 ambient · 08 reflections · 09 motion ·
10 bloom · 11 mobile · contact-sheet.png (all layers)

Layers 4 (component states) and 9 (motion) are interaction layers;
their stills differ subtly by design — hover/focus/spring behaviour
is in src/index.css under .layer-4 / .layer-9.
