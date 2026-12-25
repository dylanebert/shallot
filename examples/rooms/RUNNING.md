# Rooms

In this directory, run `bun server.ts`, then open **http://127.0.0.1:3001/** in every tab. Quick join picks a public room. To play together in private, create a room, copy its code, and have your friend type it into **Room code** and choose **Join** at that same address.

For another device, use `bun server.ts --host 0.0.0.0` and open `http://<server-ip>:3001/` on both devices. A separately hosted copy can still use `?server=ws://<server-ip>:3001`. From an HTTPS page, use `wss://` and forward both WebSocket upgrades and `/rooms` through your TLS reverse proxy. `--origin` sets the allowed browser origin for cross-origin room reservation; the demo defaults to `*`.

From a project created with the `rooms` template, run `bunx shallot publish --server fly` to publish the page to Cloudflare and the rooms server to Fly. Publish sets `VITE_SHALLOT_SERVER` in the page build. To host the two yourself, set that variable to the server's public WebSocket URL when building the page, and set `PORT` when starting the server. With `PORT` set, the server listens on all interfaces and does not serve the page.

On the static site or with `bunx vite` and no server configured, rooms stay in one tab. Open an empty party slot to add a bot. **Drop connection**, then **Resume connection** within 10 seconds, to keep your seat.

Click the scene to look with the mouse; WASD moves and Space jumps. On touch, the floating stick moves, a drag looks, and Jump jumps.
