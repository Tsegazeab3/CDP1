# Work in progress: decisions presentation (SkyMind_Decisions_Presentation.html)

Done:
- slides.html: all 16 slides + speaker notes (press N), using only the chosen options from
  decision_briefs/SkyMind_Integrated_Design_Choices.md
- extra.css: styles for the new slides (add after the original deck's CSS)
- sim_data.js: final-simulation data (modelled rak_ops flight, tracks in 800x500 canvas units) + cropped RAK satellite image
- deck.js: the original deck's script (helpers, drawWorkflow, drawTactical, slide engine), extracted for reuse

Left:
1. New canvas animations: arch, pos, msg, rates, sec, final (ids used in slides.html data-algo)
2. The two link-sweep SVG charts (replace __CHARTS__; data: ~/skymind_logs/espnow_sweep/espnow_sweep.csv)
3. Build: original CSS + extra.css + slides.html + sim_data.js + deck.js engine + new ALGOS entries + N-key notes box
