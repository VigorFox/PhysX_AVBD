PhysX 5.9 WebGPU GPU Snippets (Serverless Static / CDN Release)
================================================================

1. Local double-click (zero server, zero CLI flags):
   - Open `index.html` directly in Chrome / Edge 113+ (with WebGPU enabled).
   - Or open a specific snippet directly:
     `viewer.html?snippet=articulation_coupling`

2. Static website / CDN hosting (zero backend, zero COOP/COEP headers):
   - Upload all files in this folder as-is to GitHub Pages, Cloudflare Pages,
     Vercel, Netlify, S3/OSS/COS, jsDelivr, or any static HTTP(S) server.
   - Open `index.html` over HTTPS/HTTP.

3. Split HTML + external CDN asset hosting:
   - Host the `.js` asset files (`pxg_wgsl.data.js`, `prewarm_manifest.js`,
     `<snippet>.js`, `<snippet>.wasm.js`) on any static CDN.
   - Open `index.html?cdn=https://your-cdn.example.com/path/` (works even
     when opening `index.html` locally via `file://`, with zero CORS config).
