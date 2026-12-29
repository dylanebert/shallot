<script lang="ts">
    import "./controls.css";
    import { onMount, untrack } from "svelte";
    import type { World } from "@dylanebert/shallot";
    import { frameScene, selectScene, Viewer } from "./app";
    import { Crowd, type CrowdMode, crowdCount, leaderCount, setCrowdMode } from "./crowd";
    import { categories, samples, type Scene } from "./scenes";
    let { canvas, scene: initial, world }: { canvas: HTMLCanvasElement; scene: Scene; world: World } = $props();
    let scene = $state(untrack(() => initial));
    let loading = $state(false);
    const aspect = () => canvas.clientWidth / canvas.clientHeight;
    function select(next: Scene) {
        scene = next;
        loading = true;
        mode = "live";
        costs = { live: null, shared: null, baked: null };
        setSceneUrl(next);
        void selectScene(world, next, aspect()).then(() => {
            if (world.resource(Viewer).active !== next) return;
            canvas.dataset.scene = next;
            loading = false;
        });
    }
    function setSceneUrl(scene: Scene) {
        const url = new URL(location.href);
        url.searchParams.set("scene", scene);
        history.replaceState(null, "", url);
    }
    const modes: CrowdMode[] = ["live", "shared", "baked"];
    let mode = $state<CrowdMode>("live");
    let costs = $state<Record<CrowdMode, number | null>>({ live: null, shared: null, baked: null });
    onMount(() => {
        canvas.dataset.scene = initial;
        setSceneUrl(initial);
        const resize = new ResizeObserver(() => frameScene(world, aspect()));
        resize.observe(canvas);
        const timer = setInterval(() => {
            if (scene !== "CesiumManCrowd") return;
            const crowd = world.resource(Crowd);
            mode = crowd.mode;
            costs = { ...crowd.costs };
        }, 250);
        return () => { resize.disconnect(); clearInterval(timer); };
    });
    let open = $state(false);
    let picker: HTMLElement;
    function step(direction: number) {
        open = false;
        select(samples[(samples.findIndex(sample => sample.id === scene) + direction + samples.length) % samples.length].id);
    }
    function fitColumns(node: HTMLElement) {
        let disposed = false;
        function fit() {
            if (disposed) return;
            node.style.width = "100%";
            const style = getComputedStyle(node);
            const columns = node.querySelector<HTMLElement>(".categories")!;
            const gap = parseFloat(getComputedStyle(columns).columnGap);
            const padding = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
            const chrome = node.offsetWidth - node.clientWidth + padding;
            const available = node.clientWidth - padding;
            const width = Math.min(available, Math.ceil(Math.max(...Array.from(
                columns.querySelectorAll("button, h2"), (item) => {
                    const range = document.createRange();
                    range.selectNodeContents(item);
                    const style = getComputedStyle(item);
                    return range.getBoundingClientRect().width + parseFloat(style.paddingLeft)
                        + parseFloat(style.paddingRight) + parseFloat(style.borderLeftWidth || "0")
                        + parseFloat(style.borderRightWidth || "0");
                },
            ))));
            const count = matchMedia("(max-width: 480px)").matches ? 1 : Math.min(categories.length, Math.max(1, Math.floor((available + gap) / (width + gap))));
            columns.style.columnCount = String(count);
            // Balancing can leave trailing columns empty; the box spans only the occupied ones, so it stays centered.
            const occupied = Math.min(count, new Set(Array.from(columns.querySelectorAll("section"), (section) => Array.from(section.getClientRects(), (rect) => Math.round(rect.left))).flat()).size);
            columns.style.columnCount = String(occupied);
            node.style.width = `${occupied * width + (occupied - 1) * gap + chrome}px`;
        }
        const observer = new ResizeObserver(fit);
        observer.observe(picker);
        void document.fonts.ready.then(fit);
        return { destroy() { disposed = true; observer.disconnect(); } };
    }
    function close() { open = false; }
    function toggle() { open = !open; }
 </script>
<svelte:window onclick={(event) => { if (open && !picker.contains(event.target as Node)) close(); }} onkeydown={(event) => { if (open && event.key === "Escape") { event.preventDefault(); close(); } }} />
<section onmousedown={(event) => event.preventDefault()} bind:this={picker} class="ec picker" aria-label="glTF models">
    {#if open}
        <div use:fitColumns id="scene-list" class="scenes" aria-label="Scenes">
            <div class="categories">
                {#each categories as category}
                    <section aria-label={category.name}>
                        <h2>{category.name}</h2>
                        {#each category.scenes as sample}
                            <button tabindex="-1" onfocus={(event) => event.currentTarget.blur()} aria-current={scene === sample.id ? "true" : undefined} onclick={() => { close(); if (scene !== sample.id) select(sample.id); }}>{sample.name}</button>
                        {/each}
                    </section>
                {/each}
            </div>
        </div>
    {/if}
    <nav aria-label="Scene navigation">
        <button tabindex="-1" onfocus={(event) => event.currentTarget.blur()} aria-label="Previous scene" onclick={() => step(-1)}>&lt;</button>
        <button tabindex="-1" onfocus={(event) => event.currentTarget.blur()} class="name" aria-label="Scene" aria-controls="scene-list" aria-expanded={open} onclick={toggle}>{samples.find(sample => sample.id === scene)!.name}</button>
        <button tabindex="-1" onfocus={(event) => event.currentTarget.blur()} aria-label="Next scene" onclick={() => step(1)}>&gt;</button>
    </nav>
</section>
{#if loading}<div class="ec loading" role="status">Loading…</div>{/if}
{#if scene === "CesiumManCrowd"}
    <details open class="ec controls" aria-label="CesiumManCrowd controls">
        <summary class="panel-title">Crowd</summary>
        <div class="fields">
            <div class="row"><span>Instances</span><output>{crowdCount}</output></div>
            <div class="row">
                <label for="pose-mode">Pose</label>
                <select id="pose-mode" bind:value={mode} onchange={() => setCrowdMode(world, mode)}>
                    {#each modes as option}<option value={option}>{option}</option>{/each}
                </select>
            </div>
            <div class="row"><span>Leaders</span><output>{leaderCount}</output></div>
            <div class="row"><span>Bake rate</span><output>30 Hz</output></div>
            <h2 class="section-title">Pose CPU · ms/tick</h2>
            {#each modes as option}
                <div class="row"><span>{option}</span><output aria-label={`${option} CPU`}>{costs[option] === null ? "—" : costs[option]!.toFixed(3)}</output></div>
            {/each}
        </div>
    </details>
{/if}
