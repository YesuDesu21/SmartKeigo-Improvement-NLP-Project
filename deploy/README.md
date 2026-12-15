# Put Keigo Master online (Cloudflare quick tunnel)

1. Double-click `start-public.bat`. Two windows open: the app and the tunnel.
2. Copy the `https://....trycloudflare.com` link from the tunnel window (also saved in `deploy\tunnel.log`).
3. The link changes every time you start it, so share the new one each time.
4. Closing either window, or the PC sleeping or shutting down, takes the app offline.
5. Anyone with the link can use the app, and every conversion uses the team's API credits. Share it only with people you trust.
6. Needs `cloudflared` (`winget install --id Cloudflare.cloudflared -e`) and the project's `venv` and `.env`.
