# Rooms

In this directory, run `bun server.ts`, then open **http://127.0.0.1:3001/** in every tab. Quick join picks a public room. To play together in private, create a room, copy its code, and have your friend type it into **Room code** and choose **Join** at that same address.

To test on another device, run `bunx shallot share` from this project (or `bun ../../bin/shallot.ts share` from this example in the engine checkout). Open the printed HTTPS link on both devices, then use Quick join on both or enter the same room code. Anyone with the link can reach the built game and its server while the command runs. Stop the command to close the link. After an edit, run it again to share a new build and link. A plain HTTP LAN address does not give WebGPU the secure context it needs.

From a project created with the `rooms` template, run `bunx shallot publish --server fly` to publish the page to Cloudflare and the rooms server to Fly. Publish sets `VITE_SHALLOT_SERVER` in the page build. To host the two yourself, set that variable to the server's public WebSocket URL when building the page, and set `PORT` when starting the server. With `PORT` set, the server listens on all interfaces and does not serve the page.

On the static site or with `bunx vite` and no server configured, rooms stay in one tab. Open an empty party slot to add a bot. **Drop connection**, then **Resume connection** within 10 seconds, to keep your seat.

Click the scene to look with the mouse; WASD moves and Space jumps. On touch, the floating stick moves, a drag looks, and Jump jumps.
