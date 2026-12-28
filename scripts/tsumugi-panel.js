/* TSUMUGI overlay controls & Memory Drawer for authentic llama.cpp Standard WebUI
 * - Preserves 100% of llama.cpp WebUI (image attach/paste/drag-drop, streaming, stop, retry, new chat)
 * - Adds real controls: 思い出し ON/OFF, 自動記憶 ON/OFF, プライベート ON/OFF, 記憶一覧・L5復元確認・修正・削除
 * - Privacy default: prevents persistent IndexedDB storage of chat text & photos unless user enables it!
 */
(function () {
  if (window.__TSUMUGI_PANEL_LOADED__) return;
  window.__TSUMUGI_PANEL_LOADED__ = true;

  // Only the tab which sent the turn may see or accept its transient choice.
  const tabId = crypto.randomUUID();
  const nativeFetch = window.fetch.bind(window);
  const fresh = new Map();
  let ticket, opening, generation = 0;
  const post = (path, data, signal) => api("/tsumugi/api/"+path, {
    method:"POST", headers:{"Content-Type":"application/json","X-Tsumugi-Tab":tabId},
    body: JSON.stringify(data), signal
  });
  function cancelOpen() {
    generation++;
    clearTimeout(ticket);
    if (opening) {
      opening.abort();
      opening = null;
      post("cancel-open",{}).catch(()=>{});
    }
  }
  window.addEventListener("ts-turn", e => {
    cancelOpen();
    fresh.set(e.detail.convId,e.detail);
  });
  window.addEventListener("ts-shown", e => post("shown",{id:e.detail.id}).catch(()=>{}));
  for (const ev of ["input","compositionstart","paste","drop","submit","keydown","pagehide"])
    window.addEventListener(ev, cancelOpen, true);
  window.addEventListener("visibilitychange", () => { if (document.hidden) cancelOpen(); });
  window.addEventListener("ts-empty", e => {
    cancelOpen();
    const token=generation, url=location.href;
    const valid=()=>token===generation && url===location.href && !document.hidden &&
      !uiState.drawerOpen && !uiState.priv && uiState.read && uiState.settings?.opening &&
      !Array.from(document.querySelectorAll("textarea,[contenteditable=true]")).some(x=>x.value || x.textContent.trim());
    ticket=setTimeout(async()=>{
      if (!valid() || !uiState.activeSlotId) return;
      const controller=opening=new AbortController();
      try {
        const r=await post("open",{slot:uiState.activeSlotId,revision:uiState.revision},controller.signal);
        if (r.line && valid() && r.revision===uiState.revision) {
          const status=await api("/tsumugi/api/status");
          if (valid() && status.memory_revision===r.revision && status.active_slot_id===uiState.activeSlotId &&
              status.settings.opening && status.settings.read_enabled && !status.settings.private_mode)
            await e.detail(r.line,valid);
        }
      } catch (_) {} finally { if(opening===controller) opening=null; }
    },1150);
  });
  window.fetch = (input, init) => {
    const url = new URL(input instanceof Request ? input.url : input, location.href);
    if (url.origin === location.origin &&
        ["/v1/chat/completions", "/tsumugi/api/status", "/tsumugi/api/choice", "/tsumugi/api/settings"].includes(url.pathname)) {
      const headers = new Headers(init?.headers || (input instanceof Request ? input.headers : undefined));
      headers.set("X-Tsumugi-Tab", tabId);
      const chat = location.hash.match(/^#\/chat\/([a-z0-9-]+)/i)?.[1];
      if (chat) headers.set("X-Tsumugi-Chat", chat);
      if (["/v1/chat/completions","/tsumugi/api/settings"].includes(url.pathname) && uiState.revision) {
        headers.set("X-Tsumugi-Slot", uiState.activeSlotId || "none");
      }
      if (url.pathname === "/v1/chat/completions") {
        const id=headers.get("X-Conversation-Id") || chat;
        const turn=fresh.get(id);
        headers.set("X-Tsumugi-Turn",turn?.id || "skip");
        if(turn?.userId){
          headers.set("Idempotency-Key",turn.userId);
          headers.set("X-Tsumugi-Times",JSON.stringify(turn.times.slice(-128)));
        }
        fresh.delete(id);
        if (turn && uiState.deep) {
          headers.set("X-Tsumugi-Deep", "1");
          uiState.deep = false;
          uiState.researching = true;
          if (document.getElementById("tsumugi-bar").classList.contains("ts-open"))
            document.getElementById("ts-bar-pill")?.click();
          const note = document.getElementById("ts-deep-status");
          note.textContent = "いま、調べています…";
          renderBar();
          return nativeFetch(input, { ...init, headers }).finally(() => {
            uiState.researching = false;
            note.textContent = "";
            renderBar();
          });
        }
      }
      return nativeFetch(input, { ...init, headers });
    }
    return nativeFetch(input, init);
  };

  function showChoice(choice) {
    const prior = document.getElementById("ts-save-choice");
    if (prior && prior.dataset.token === choice?.token) return;
    prior?.remove();
    if (!choice) return;
    const dialog = document.createElement("dialog");
    dialog.id = "ts-save-choice";
    dialog.dataset.token = choice.token;
    dialog.innerHTML = `
      <strong>この内容を記憶に残しますか？</strong>
      <p style="margin:12px 0;white-space:pre-wrap;overflow-wrap:anywhere"></p>
      <small>2分以内に選ばなければ保存しません。</small>
      <div style="display:flex;gap:10px;margin-top:14px;justify-content:end">
        <button class="ts-btn" data-choice="no" autofocus>保存しない</button>
        <button class="ts-btn on" data-choice="yes">記憶に保存</button>
      </div>`;
    dialog.querySelector("p").textContent = choice.parts.join("\n");
    const decide = async (save) => {
      if (dialog.dataset.busy) return;
      dialog.dataset.busy = "1";
      try {
        const result = await api("/tsumugi/api/choice", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ token: choice.token, save }),
        });
        showToast(result.notice_ja || "登録済みです");
      } catch (e) { showToast(e.message); }
      dialog.remove();
      await syncStatus();
    };
    dialog.querySelector('[data-choice="no"]').onclick = () => decide(false);
    dialog.querySelector('[data-choice="yes"]').onclick = () => decide(true);
    dialog.oncancel = (e) => { e.preventDefault(); decide(false); };
    document.body.appendChild(dialog);
    dialog.showModal();
  }

  const uiState = {
    deep: false,
    researching: false,
    read: true,
    write: true,
    priv: false,
    persistHist: false,
    activeSlotId: "main",
    activeSlotName: "メイン",
    slots: [],
    lastSeq: 0,
    decodedCache: {},
    drawerOpen: false,
  };

  async function api(path, opts = {}) {
    const r = await fetch(path, opts);
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
    return j;
  }

  // Clear llama.cpp WebUI IndexedDB databases when persist_browser_history is OFF (default privacy guard)
  async function clearBrowserHistoryDBs() {
    // Do not remove unrelated (or another slot's opted-in) history.
    try { indexedDB.deleteDatabase("LlamaUi"+(window.__tsSlot || "")); } catch (_) {}
  }

  function injectStyles() {
    const st = document.createElement("style");
    st.textContent = `
      #ts-save-choice {
        width: min(90vw, 390px); max-height: 78dvh; overflow: auto; margin: auto;
        border: 1px solid #8dbcb0; border-radius: 16px; padding: 20px;
        color: #1f2421; background: white; font-size: 15px;
      }
      #ts-save-choice::backdrop { background: rgba(15,28,26,.5); }
      #ts-save-choice button { min-height: 44px; font-size: 14px; }
      #ts-personal { display:block; max-height:32dvh; overflow:auto; flex-shrink:0; }
      #ts-personal label { display:flex; align-items:center; gap:9px; min-height:34px; font-size:13px; }
      #ts-personal input[type=checkbox] { width:18px; height:18px; accent-color:#246757; }
      .ts-dbody { min-height:110px; }
      #tsumugi-drawer { overflow-y:auto; }
      .ts-prev { overflow-wrap: anywhere; white-space: pre-wrap; }
      .ts-dup { color: #ad6508; font-size: 12px; }
      #tsumugi-bar {
        position: fixed; top: 8px; right: 14px; z-index: 99990;
        display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
        background: rgba(255,255,255,0.95); color: #1f2421;
        border: 1px solid #d7d2c8; border-radius: 12px; padding: 5px 9px;
        box-shadow: 0 3px 14px rgba(0,0,0,0.12);
        font-family: "Noto Sans JP", system-ui, sans-serif; font-size: 12.5px;
      }
      @media (prefers-color-scheme: dark) {
        #tsumugi-bar { background: rgba(30,33,36,0.95); color: #eceae4; border-color: #3d434a; }
        #tsumugi-drawer { background: #1e2124 !important; color: #eceae4 !important; border-color: #3d434a !important; }
        .ts-card { background: #262a2e !important; border-color: #3d434a !important; }
        .ts-btn { background: #2b3035 !important; color: #eceae4 !important; border-color: #464d55 !important; }
      }
      .ts-brand { font-weight: 700; color: #3d6b5e; padding: 0 4px; }
      .ts-btn {
        font: inherit; font-size: 12px; padding: 4px 9px; border-radius: 7px;
        border: 1px solid #d0cabf; background: #faf8f5; color: #262420; cursor: pointer;
      }
      .ts-sel {
        font: inherit; font-size: 12px; padding: 4px 8px; border-radius: 7px;
        border: 1px solid #8dbcb0; background: #e6f2ee; color: #245245; font-weight: 600;
        cursor: pointer; max-width: 190px;
      }
      .ts-sel.unmounted {
        border-color: #cfc9bd; background: #f3f1ec; color: #6b655c;
      }
      @media (prefers-color-scheme: dark) {
        .ts-sel { background: #223833 !important; color: #bfe8da !important; border-color: #3f6f62 !important; }
        .ts-sel.unmounted { background: #2b3035 !important; color: #aaa59c !important; border-color: #464d55 !important; }
        .ts-slotbox { background: #262a2e !important; border-color: #3d434a !important; }
      }
      .ts-slotbox {
        padding: 9px 12px; border-bottom: 1px solid #e2ddd3; background: #f7f5f0;
        display: flex; flex-direction: column; gap: 7px; font-size: 12px;
      }
      .ts-slotrow { display: flex; gap: 5px; flex-wrap: wrap; align-items: center; }
      .ts-btn:hover { filter: brightness(0.96); }
      .ts-btn.on { background: #e6f2ee !important; border-color: #8dbcb0 !important; color: #245245 !important; font-weight: 600; }
      .ts-btn.priv { background: #efeafd !important; border-color: #b4a2eb !important; color: #4c3b85 !important; font-weight: 600; }
      .ts-btn.danger { color: #b91c1c !important; border-color: #f0baba !important; }
      #ts-deep-status:not(:empty) {
        position: fixed; top: 56px; left: 50%; transform: translateX(-50%);
        z-index: 99989; width: max-content; max-width: 94vw; pointer-events: none;
        padding: 8px 13px; font: 13px/1.5 system-ui,sans-serif; border-radius: 14px;
        color: white; background: #245245; box-shadow: 0 2px 8px #0002;
      }
      #ts-btn-deep:disabled { opacity: 0.6; cursor: default; }
      #tsumugi-toast {
        position: fixed; pointer-events:none; bottom: 116px; right: 18px; z-index: 99995;
        max-width: 380px; padding: 9px 14px; border-radius: 10px;
        background: #245245; color: #fff; font-size: 12.5px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.2); display: none;
        font-family: "Noto Sans JP", system-ui, sans-serif;
      }
      #tsumugi-drawer {
        position: fixed; top: 0; right: -430px; width: 410px; max-width: 94vw; height: 100%;
        background: #fff; color: #1f2421; border-left: 1px solid #d7d2c8;
        box-shadow: -6px 0 24px rgba(0,0,0,0.16); z-index: 99998;
        display: flex; flex-direction: column; transition: right 0.2s ease;
        font-family: "Noto Sans JP", system-ui, sans-serif;
      }
      #tsumugi-drawer.open { right: 0; }
      .ts-dhead { padding: 12px 14px; border-bottom: 1px solid #e2ddd3; display: flex; justify-content: space-between; align-items: center; }
      .ts-dsub { padding: 8px 14px; font-size: 11.5px; opacity: 0.8; border-bottom: 1px solid #e2ddd3; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
      .ts-dbody { flex: 1; overflow-y: auto; padding: 10px 12px; display: flex; flex-direction: column; gap: 9px; }
      .ts-card { border: 1px solid #e2ddd3; border-radius: 9px; padding: 9px 11px; background: #faf8f5; font-size: 12.5px; }
      .ts-tag { font-weight: 600; color: #2e6052; font-size: 11.5px; }
      .ts-prev { margin: 6px 0; line-height: 1.5; }
      .ts-note { font-size: 11px; opacity: 0.72; margin-bottom: 5px; }
      .ts-acts { display: flex; gap: 6px; flex-wrap: wrap; }
      .ts-edit { margin-top: 7px; display: none; flex-direction: column; gap: 5px; }
      .ts-edit input { min-width: 0; padding: 6px 8px; border-radius: 6px; border: 1px solid #cfc9bd; font: inherit; font-size: 16px; }
    `;
    document.head.appendChild(st);
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById("tsumugi-toast");
    if (!el || !msg) return;
    el.textContent = msg;
    el.style.display = "block";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.style.display = "none"; }, 5500);
  }

  function renderSlotSelect() {
    const sel = document.getElementById("ts-slot-select");
    if (!sel) return;
    const curVal = uiState.activeSlotId || "__none__";
    const opts = [];
    for (const sl of uiState.slots || []) {
      const lbl = `${sl.name} (${sl.count || 0}件)`;
      opts.push(`<option value="${sl.id}">${lbl}</option>`);
    }
    opts.push(`<option value="__none__">未装着（記憶なし）</option>`);
    sel.innerHTML = opts.join("");
    sel.value = curVal;
    sel.className = "ts-sel" + (uiState.activeSlotId ? "" : " unmounted");

    const curBadge = document.getElementById("ts-drawer-slot-name");
    if (curBadge) curBadge.textContent = uiState.activeSlotName || "未装着（記憶なし）";
    const bUnm = document.getElementById("ts-slot-unmount");
    const bRen = document.getElementById("ts-slot-rename");
    const bExp = document.getElementById("ts-slot-export");
    const bDel = document.getElementById("ts-slot-delete");
    const mounted = !!uiState.activeSlotId;
    const isDefault = uiState.activeSlotId === "main";
    if (bUnm) bUnm.disabled = !mounted;
    if (bRen) bRen.disabled = !mounted;
    if (bExp) bExp.disabled = !mounted;
    if (bDel) bDel.disabled = !mounted || isDefault;
  }

  function renderBar() {
    const bRead = document.getElementById("ts-btn-read");
    const bWrite = document.getElementById("ts-btn-write");
    const bPriv = document.getElementById("ts-btn-priv");
    const bSearch = document.getElementById("ts-btn-search");
    if (bSearch) {
      bSearch.className = "ts-btn" + (uiState.search ? " on" : "");
      bSearch.textContent = "ネット検索: " + (uiState.search ? "ON" : "OFF");
    }
    const pillSearch = document.getElementById("ts-pill-search");
    if (!uiState.search || uiState.priv) uiState.deep = false;
    const deep = document.getElementById("ts-btn-deep");
    deep.disabled = !uiState.search || uiState.priv || uiState.researching;
    deep.classList.toggle("on", uiState.deep);
    deep.setAttribute("aria-pressed", String(uiState.deep));
    deep.textContent = uiState.deep ? "深く調べる: 次の1回" : "深く調べる: OFF";
    if (pillSearch) {
      pillSearch.style.display = uiState.search ? "" : "none";
      pillSearch.textContent = uiState.deep ? "次は深掘り" : "🔍検索ON";
    }
    const bHist = document.getElementById("ts-btn-hist");
    if (!bRead) return;
    const mounted = !!uiState.activeSlotId;
    bPriv.className = "ts-btn" + (uiState.priv ? " priv" : "");
    bPriv.textContent = "プライベート: " + (uiState.priv ? "ON" : "OFF");
    bRead.className = "ts-btn" + (mounted && !uiState.priv && uiState.read ? " on" : "");
    bRead.textContent = "思い出し: " + (mounted ? (uiState.read ? "ON" : "OFF") : "未装着");
    bRead.disabled = uiState.priv || !mounted;
    bWrite.className = "ts-btn" + (mounted && !uiState.priv && uiState.write ? " on" : "");
    bWrite.textContent = "自動記憶: " + (mounted ? (uiState.write ? "ON" : "OFF") : "未装着");
    bWrite.disabled = uiState.priv || !mounted;
    if (bHist) {
      bHist.textContent = "履歴保存: " + (uiState.persistHist ? "ON" : "OFF");
    }
    renderSlotSelect();
  }

  async function syncStatus(isInit = false) {
    try {
      const s = await api("/tsumugi/api/status");
      showChoice(s.save_choice);
      if (uiState.researching && s.deep_progress)
        document.getElementById("ts-deep-status").textContent = s.deep_progress;
      const changed = s.active_slot_id !== uiState.activeSlotId || s.memory_revision !== uiState.revision;
      if (changed) {
        ++drawerRequest;
        uiState.revision = s.memory_revision;
        uiState.decodedCache = {};
        document.getElementById("ts-drawer-body")?.replaceChildren();
      }
      if (uiState.revision && uiState.settings && (uiState.activeSlotId !== s.active_slot_id ||
          uiState.priv !== s.settings.private_mode || uiState.persistHist !== s.settings.persist_browser_history)) {
        cancelOpen();
        history.replaceState(null,"",location.pathname);
        location.reload();
        return;
      }
      uiState.settings=s.settings;
      for(const input of document.querySelectorAll("[data-ts-key]")){
        input.checked=!!s.settings[input.dataset.tsKey];
        input.disabled=!s.active_slot_id || s.settings.private_mode;
      }
      const days=document.getElementById("ts-topic-days");
      if(days && document.activeElement!==days) days.value=s.settings.topic_days;
      const quiet=document.getElementById("ts-unmute");
      if(quiet) quiet.hidden=!(s.settings.quiet_until > Date.now()/1000);
      uiState.read = !!s.settings.read_enabled;
      const decodeAll=document.getElementById("ts-decode-all");
      if(decodeAll) decodeAll.disabled=!uiState.read||s.settings.private_mode;
      uiState.write = !!s.settings.write_enabled;
      uiState.priv = !!s.settings.private_mode;
      uiState.persistHist = !!s.settings.persist_browser_history;
      uiState.search = !!s.settings.web_search;
      uiState.activeSlotId = s.active_slot_id || null;
      uiState.activeSlotName = s.active_slot_name || "未装着（記憶なし）";
      uiState.slots = s.slots || [];
      if (changed && uiState.drawerOpen) loadDrawer(false);
      const cntEl = document.getElementById("ts-mem-cnt");
      if (cntEl) cntEl.textContent = s.memory_counts.active_total || 0;
      window.__tsLlamaReady = !!s.llama_ready;
      window.__tsLlamaState = s.llama_state || (s.llama_ready ? "ready" : "unloaded");
      // Self-heal stale live documents: if the server-side panel version
      // moved on while this tab/PWA document stayed alive (frozen/restored
      // pages keep running old JS), reload once to pick up the fresh code.
      if (s.panel_version) {
        try {
          const seenVer = sessionStorage.getItem("ts-panel-ver");
          if (seenVer !== s.panel_version) {
            sessionStorage.setItem("ts-panel-ver", s.panel_version);
            if (seenVer !== null) location.reload();
          }
        } catch (_) {}
      }
      renderBar();

      if (isInit && !uiState.persistHist && !uiState.priv) {
        clearBrowserHistoryDBs();
      }
      if (s.last_event && s.last_event.seq !== uiState.lastSeq) {
        uiState.lastSeq = s.last_event.seq;
        if (!isInit) {
          const ev = s.last_event;
          const parts = [];
          if (!ev.operation && ev.recalled_ids?.length) parts.push("記憶を参考にしました");
          if (ev.notice_ja) parts.push(ev.notice_ja);
          if (parts.length) showToast(parts.join(" / "));
          if (uiState.drawerOpen) loadDrawer(false);
        }
      }
    } catch (_) {}
  }

  // Hints only. A similar phrase may have opposite polarity. Never merge or delete it.
  function markCandidates(container) {
    const cards = [...container.querySelectorAll(".ts-card")];
    const grams = cards.map(card => {
      const text = uiState.decodedCache[card.dataset.memId] || "";
      if (!text || text.startsWith("復元した文が")) return new Set();
      return new Set(Array.from(text.matchAll(/(?=(..))/gu), m => m[1]));
    });
    cards.forEach((card, i) => {
      const others = [];
      grams.forEach((g, j) => {
        if (i === j || !g.size || !grams[i].size || card.dataset.state !== "active" || cards[j].dataset.state !== "active") return;
        const common = [...g].filter(pair => grams[i].has(pair)).length;
        if (2 * common / (g.size + grams[i].size) >= .6) others.push(j + 1);
      });
      card.querySelector(".ts-dup").textContent = others.length
        ? "重複候補 " + others.map(n => "#" + n).join("・") + "　違いを確認し、不要な方だけ削除してください" : "";
    });
  }

  const japanClock = new Intl.DateTimeFormat("ja-JP", {
    timeZone: "Asia/Tokyo", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  });
  function memoryTime(m) {
    const raw = m.spoken_at || m.first_saved || m.created_at;
    if (!raw || !/(?:Z|[+-]\d{2}:?\d{2})$/.test(raw)) return "発言日時不明";
    const date = new Date(raw.replace(/([+-]\d{2})(\d{2})$/, "$1:$2"));
    if (!Number.isFinite(date.getTime())) return "発言日時不明";
    return (m.spoken_at ? "発言 " : "保存 ") + japanClock.format(date) + " JST";
  }

  let drawerRequest = 0;
  async function loadDrawer(decodeAll = false) {
    const serial = ++drawerRequest;
    const body = document.getElementById("ts-drawer-body");
    if (!body) return;
    body.innerHTML = `<div style="padding:8px;opacity:0.7;">${decodeAll ? "L5数値記憶から復元中..." : "読み込み中..."}</div>`;
    try {
      const d = await api("/tsumugi/api/memories" + (decodeAll ? "?decode=1" : ""));
      if (serial !== drawerRequest || d.active_slot_id !== uiState.activeSlotId) return;
      document.getElementById("ts-mem-cnt").textContent = d.counts.active_total || 0;
      if (!d.active_slot_id) {
        body.innerHTML = `<div style="padding:10px;opacity:0.75;">現在は記憶枠が「未装着（記憶なし）」です。上のドロップダウンから枠を選ぶか、「＋新しい枠」で作成できます。</div>`;
        return;
      }
      const items = d.memories || [];
      if (!items.length) {
        body.innerHTML = `<div style="padding:10px;opacity:0.7;">まだ記憶はありません。普段どおり話しかけると必要に応じて覚えます。</div>`;
        return;
      }
      body.innerHTML = "";
      for (const [index, m] of items.entries()) {
        if (m.restored_from_l5 && m.restored_preview) uiState.decodedCache[m.id] = m.restored_preview;
        const prev = uiState.decodedCache[m.id] || "";
        const card = document.createElement("div");
        card.className = "ts-card";
        card.dataset.memId = m.id;
        card.innerHTML = `
          <div style="display:flex;justify-content:space-between;gap:6px;">
            <span class="ts-tag"></span>
            <span style="opacity:0.7;font-size:11px;">${memoryTime(m)}</span>
          </div>
          <div class="ts-prev" id="ts_p_${m.id}"></div>
          <div class="ts-note" id="ts_n_${m.id}">${prev ? "復元表示（保存時の文と照合。過去の記憶は要約の場合があります）" : ""}</div>
          <div class="ts-dup"></div>
          <div class="ts-acts">
            <button class="ts-btn" data-act="decode">内容確認</button>
            <button class="ts-btn" data-act="edit">修正</button>
            <button class="ts-btn danger" data-act="delete">削除</button>
          </div>
          <div class="ts-edit" id="ts_e_${m.id}">
            <select class="ts-sel" aria-label="記憶の分類">
              <option value="episode">出来事・経験</option><option value="fact">基本情報・呼び名</option>
              <option value="preference">好み・苦手</option><option value="goal">予定・希望</option>
              <option value="style">話し方・要望</option>
            </select>
            <input type="text" id="ts_i_${m.id}" autocomplete="off" placeholder="正しい内容を入力">
            <div style="display:flex;gap:5px;">
              <button class="ts-btn on" data-act="save">保存</button>
              <button class="ts-btn" data-act="cancel">キャンセル</button>
            </div>
          </div>
        `;
        card.querySelector("select").value = m.kind;
        card.querySelector(".ts-tag").textContent = "#" + (index + 1) + " " + m.kind_label +
          (m.topic_tag === m.kind ? "" : " / " + m.topic_tag);
        card.dataset.state = m.status;
        const tag = card.querySelector(".ts-tag");
        if (m.plan_day || m.status !== "active") {
          tag.textContent = (m.status === "active" ? "予定" : m.status_label) + "　" + (m.plan_day || m.kind_label);
          tag.style.color = m.status === "active" ? "#106c56" : m.status === "candidate" ? "#985400" : "#646464";
        }
        card.querySelector('[data-act="decode"]').disabled=!uiState.read;
        const owner=m.owner==="self" ? "紡・"+(m.strength>=2?"定着した好み":"仮の好み・関心") :
                    m.owner==="shared" ? "一緒の思い出" : "あなた";
        tag.textContent=owner+"　"+(m.owner==="user"?tag.textContent:m.status==="active"?"":m.status_label);
        if(m.owner!=="user") card.querySelector("select").disabled=true;
        if (m.status !== "active") card.querySelector('[data-act="edit"]').hidden = true;
        if (m.status === "previous") card.querySelector('[data-act="delete"]').hidden = true;
        card.querySelector(".ts-prev").textContent = prev || "「内容確認」で復元表示";
        card.querySelector('[data-act="decode"]').onclick = async (ev) => {
          ev.target.disabled = true; ev.target.textContent = "復元中...";
          try {
            const r = await api(`/tsumugi/api/memories/${m.id}/decode`, { method: "POST" });
            if (!card.isConnected || serial !== drawerRequest) return;
            uiState.decodedCache[m.id] = r.restored_preview;
            card.querySelector(`#ts_p_${m.id}`).textContent = r.restored_preview;
            card.querySelector(`#ts_n_${m.id}`).textContent = "復元表示（保存時の文と照合。過去の記憶は要約の場合があります）";
            markCandidates(body);
          } catch (e) {
            showToast("復元できませんでした。一覧を更新してください。");
          } finally {
            ev.target.disabled = false; ev.target.textContent = "内容確認";
          }
        };
        card.querySelector('[data-act="edit"]').onclick = () => { card.querySelector(`#ts_e_${m.id}`).style.display = "flex"; };
        card.querySelector('[data-act="cancel"]').onclick = () => { card.querySelector(`#ts_e_${m.id}`).style.display = "none"; };
        card.querySelector('[data-act="save"]').onclick = async (ev) => {
          const val = card.querySelector(`#ts_i_${m.id}`).value.trim();
          if (!val) return;
          ev.target.disabled = true; ev.target.textContent = "更新中...";
          try {
            const r = await api(`/tsumugi/api/memories/${m.id}/update`, {
              method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: val, kind: card.querySelector("select").value }),
            });
            delete uiState.decodedCache[m.id];
            if (r.new_id && r.restored_preview) uiState.decodedCache[r.new_id] = r.restored_preview;
            showToast("記憶を更新しました");
            await loadDrawer(false);
          } catch (e) {
            alert("更新失敗: " + e.message);
            ev.target.disabled = false; ev.target.textContent = "保存";
          }
        };
        card.querySelector('[data-act="delete"]').onclick = async () => {
          if (!confirm("この記憶を削除しますか？（関連旧版も物理削除されます）")) return;
          await api(`/tsumugi/api/memories/${m.id}`, { method: "DELETE" });
          delete uiState.decodedCache[m.id];
          showToast("記憶を削除しました");
          await loadDrawer(false);
        };
        body.appendChild(card);
      }
      markCandidates(body);
    } catch (e) {
      body.innerHTML = `<div style="color:#b91c1c;padding:8px;">一覧取得エラー: ${e.message}</div>`;
    }
  }

  function mountUI() {
    injectStyles();
    const bar = document.createElement("div");
    bar.id = "tsumugi-bar";
    bar.innerHTML = `
      <span class="ts-brand">紡</span>
      <select id="ts-slot-select" class="ts-sel" title="記憶枠の切替・取り外し（再起動不要）"></select>
      <button id="ts-btn-read" class="ts-btn on">思い出し: ON</button>
      <button id="ts-btn-write" class="ts-btn on">自動記憶: ON</button>
      <button id="ts-btn-search" class="ts-btn" title="ONのとき、時事や外部の事実が必要な質問でネット検索して回答に使います（質問文が外部の検索エンジンに送られます）">ネット検索: OFF</button>
      <button id="ts-btn-deep" class="ts-btn" aria-pressed="false" disabled title="ネット検索ONで次の質問だけ複数のページを調べます">深く調べる: OFF</button>
      <button id="ts-btn-priv" class="ts-btn">プライベート: OFF</button>
      <button id="ts-btn-mem" class="ts-btn">記憶一覧 (<span id="ts-mem-cnt">0</span>)</button>
      <button id="ts-btn-shutdown" class="ts-btn danger" title="サーバーを停止してGPUメモリを解放します">サーバー停止</button>
    `;
    document.body.appendChild(bar);
    const progress = document.createElement("div");
    progress.id = "ts-deep-status";
    progress.setAttribute("role", "status");
    document.body.appendChild(progress);

    const toast = document.createElement("div");
    toast.id = "tsumugi-toast";
    document.body.appendChild(toast);

    const drawer = document.createElement("aside");
    drawer.id = "tsumugi-drawer";
    drawer.innerHTML = `
      <div class="ts-dhead">
        <strong>紡 記憶一覧（純L5数値記憶）</strong>
        <button id="ts-close-drawer" class="ts-btn">閉じる</button>
      </div>
      <div class="ts-slotbox">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <span>現在の記憶枠: <strong id="ts-drawer-slot-name">メイン</strong></span>
          <button id="ts-slot-new" class="ts-btn on">＋新しい枠</button>
        </div>
        <div class="ts-slotrow">
          <button id="ts-slot-unmount" class="ts-btn" title="記憶枠を外して素のモデルにします">取り外す</button>
          <button id="ts-slot-rename" class="ts-btn">名前変更</button>
          <button id="ts-slot-export" class="ts-btn" title="現在の記憶枠をZIPで書き出します">書き出し</button>
          <button id="ts-slot-import" class="ts-btn" title="書き出した記憶枠ZIPを装着します">読み込み</button>
          <button id="ts-slot-delete" class="ts-btn danger" title="追加した記憶枠を物理削除します">枠を削除</button>
          <input id="ts-slot-file" type="file" accept=".zip" style="display:none;">
        </div>
      </div>
      <details id="ts-personal" class="ts-slotbox" open>
        <summary style="cursor:pointer;font-weight:600;">紡の好みと話しかけ方</summary>
        <label><input type="checkbox" data-ts-key="remember_self"> 紡の好みを覚える</label>
        <label><input type="checkbox" data-ts-key="suggest"> 会話中の話題提案</label>
        <label><input type="checkbox" data-ts-key="opening"> 開いたときのひとこと（1日1回まで）</label>
        <label>同じ話題の間隔 <input id="ts-topic-days" type="number" min="2" max="30" style="width:50px;border:1px solid #aaa;border-radius:6px;text-align:center"> 日以上</label>
        <button id="ts-unmute" hidden class="ts-btn">今日のお休みを解除</button>
      </details>
      <div class="ts-dsub">
        <button id="ts-btn-hist" class="ts-btn" title="既定OFF：ブラウザに過去チャット本文と写真を残しません">履歴保存: OFF</button>
        <button id="ts-decode-all" class="ts-btn">すべて内容確認</button>
      </div>
      <div id="ts-drawer-body" class="ts-dbody"></div>
    `;
    document.body.appendChild(drawer);
    const saveSetting=async patch=>{
      cancelOpen();
      try { await post("settings",patch); } catch(e) {showToast(e.message);}
      await syncStatus();
    };
    drawer.querySelectorAll("[data-ts-key]").forEach(input=>{
      input.onchange=()=>saveSetting({[input.dataset.tsKey]:input.checked});
    });
    drawer.querySelector("#ts-unmute").onclick=()=>saveSetting({quiet_until:0});
    drawer.querySelector("#ts-topic-days").onchange=e=>saveSetting({topic_days:Number(e.target.value)});

    document.getElementById("ts-slot-select").onchange = async (ev) => {
      const val = ev.target.value;
      const sid = val === "__none__" ? null : val;
      try {
        const r = await api("/tsumugi/api/slots/select", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ slot_id: sid }),
        });
        uiState.decodedCache = {};
        showToast(r.active_slot_id ? `記憶枠を「${r.active_slot_name}」に切り替えました` : "記憶枠を取り外しました（未装着）");
        await syncStatus();
        if (uiState.drawerOpen) await loadDrawer(false);
      } catch (e) {
        alert("枠の切替に失敗: " + e.message);
      }
    };

    document.getElementById("ts-slot-new").onclick = async () => {
      const name = prompt("新しい記憶枠の名前を入力してください（例: 仕事、趣味、ゲーム）");
      if (!name || !name.trim()) return;
      try {
        const r = await api("/tsumugi/api/slots", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: name.trim(), activate: true }),
        });
        uiState.decodedCache = {};
        showToast(`新しい記憶枠「${r.slot.name}」を作成して装着しました`);
        await syncStatus();
        if (uiState.drawerOpen) await loadDrawer(false);
      } catch (e) {
        alert("作成失敗: " + e.message);
      }
    };

    document.getElementById("ts-slot-unmount").onclick = async () => {
      await api("/tsumugi/api/slots/select", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ slot_id: null }),
      });
      uiState.decodedCache = {};
      showToast("記憶枠を取り外しました（未装着・記憶なし）");
      await syncStatus();
      if (uiState.drawerOpen) await loadDrawer(false);
    };

    document.getElementById("ts-slot-rename").onclick = async () => {
      if (!uiState.activeSlotId) return;
      const name = prompt("記憶枠の新しい名前を入力してください", uiState.activeSlotName);
      if (!name || !name.trim()) return;
      try {
        await api(`/tsumugi/api/slots/${uiState.activeSlotId}/rename`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: name.trim() }),
        });
        showToast(`記憶枠の名前を「${name.trim()}」に変更しました`);
        await syncStatus();
      } catch (e) {
        alert("名前変更失敗: " + e.message);
      }
    };

    document.getElementById("ts-slot-export").onclick = () => {
      if (!uiState.activeSlotId) return;
      window.location.href = `/tsumugi/api/slots/${uiState.activeSlotId}/export`;
      showToast(`記憶枠「${uiState.activeSlotName}」をZIPで書き出しました`);
    };

    const slotFileInput = document.getElementById("ts-slot-file");
    document.getElementById("ts-slot-import").onclick = () => slotFileInput.click();
    slotFileInput.onchange = async () => {
      const f = slotFileInput.files && slotFileInput.files[0];
      slotFileInput.value = "";
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      try {
        const r = await api("/tsumugi/api/slots/import", { method: "POST", body: fd });
        uiState.decodedCache = {};
        showToast(`記憶枠「${r.slot.name}」を読み込んで装着しました`);
        await syncStatus();
        if (uiState.drawerOpen) await loadDrawer(false);
      } catch (e) {
        alert("読み込み失敗: " + e.message);
      }
    };

    document.getElementById("ts-slot-delete").onclick = async () => {
      if (!uiState.activeSlotId || uiState.activeSlotId === "main") return;
      if (!confirm(`記憶枠「${uiState.activeSlotName}」と中のL5記憶を完全に削除しますか？（元に戻せません）`)) return;
      try {
        await api(`/tsumugi/api/slots/${uiState.activeSlotId}`, { method: "DELETE" });
        uiState.decodedCache = {};
        showToast("記憶枠を削除しました（現在は未装着です）");
        await syncStatus();
        if (uiState.drawerOpen) await loadDrawer(false);
      } catch (e) {
        alert("削除失敗: " + e.message);
      }
    };

    document.getElementById("ts-btn-read").onclick = async () => {
      await api("/tsumugi/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ read_enabled: !uiState.read }) });
      await syncStatus();
    };
    document.getElementById("ts-btn-write").onclick = async () => {
      await api("/tsumugi/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ write_enabled: !uiState.write }) });
      await syncStatus();
    };
    document.getElementById("ts-btn-deep").onclick = () => {
      uiState.deep = !uiState.deep;
      renderBar();
      showToast(uiState.deep ? "次の質問だけ、検索語を外部に送って深く調べます" : "深く調べる OFF");
    };
    document.getElementById("ts-btn-search").onclick = async () => {
      const next = !uiState.search;
      await api("/tsumugi/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ web_search: next }) });
      showToast(next ? "ネット検索 ON（時事などの質問で外部検索エンジンに質問文を送って調べます）" : "ネット検索 OFF");
      await syncStatus();
    };
    document.getElementById("ts-btn-priv").onclick = async () => {
      const next = !uiState.priv;
      await api("/tsumugi/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ private_mode: next }) });

      showToast(next ? "プライベート会話 ON（記憶の読書き・履歴保存を停止）" : "プライベート会話 OFF");
      await syncStatus();
    };
    document.getElementById("ts-btn-hist").onclick = async () => {
      const next = !uiState.persistHist;
      await api("/tsumugi/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ persist_browser_history: next }) });
      if (!next) clearBrowserHistoryDBs();
      showToast(next ? "ブラウザ履歴保存を ON にしました" : "ブラウザ履歴保存を OFF にし、過去履歴を消去しました");
      await syncStatus();
    };
    document.getElementById("ts-btn-mem").onclick = () => {
      cancelOpen();
      uiState.drawerOpen = true;
      drawer.classList.add("open");
      loadDrawer(false);
    };
    document.getElementById("ts-close-drawer").onclick = () => {
      uiState.drawerOpen = false;
      drawer.classList.remove("open");
    };
    document.getElementById("ts-decode-all").onclick = () => loadDrawer(true);

    let pollTimer = null;
    document.getElementById("ts-btn-shutdown").onclick = async () => {
      if (!confirm("紡（llama.cpp版）のサーバーを停止して GPU メモリを解放しますか？\n（再開するときはアプリ一覧の「紡（llama.cpp版）」から起動できます）")) {
        return;
      }
      const btn = document.getElementById("ts-btn-shutdown");
      btn.disabled = true;
      btn.textContent = "停止中...";
      if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
      try {
        if (!uiState.persistHist && !uiState.priv) clearBrowserHistoryDBs();
        await api("/tsumugi/api/shutdown", { method: "POST" });
      } catch (_) {}
      bar.innerHTML = `<span class="ts-brand">紡</span><span style="padding:2px 6px;font-weight:600;color:#b91c1c;">サーバー停止完了（GPUメモリを解放しました）— このタブは閉じて大丈夫です</span>`;
      drawer.classList.remove("open");
      showToast("サーバーを停止し、GPUメモリを解放しました。");
    };

    window.addEventListener("beforeunload", () => {
      if (!uiState.persistHist && !uiState.priv) clearBrowserHistoryDBs();
    });

    syncStatus(true);
    pollTimer = setInterval(() => syncStatus(false), 2500);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountUI);
  } else {
    mountUI();
  }
})();

// --- Daily-04 addon (2026-12-28): compact bar on small screens ---
(function () {
  var st = document.createElement("style");
  st.textContent = "@media (max-width: 640px){"
    + "#tsumugi-bar{top:6px;right:6px;left:6px;font-size:11px;padding:4px 6px;gap:4px;max-height:34vh;overflow-y:auto}"
    + "#tsumugi-bar .ts-btn{font-size:11px;padding:3px 6px}"
    + "#tsumugi-bar .ts-sel{max-width:110px;font-size:11px}"
    + ".ts-toast{left:12px;right:12px;bottom:12px;max-width:none}"
    + "}";
  document.head.appendChild(st);
})();

// --- Fix (2026-12-28): always-available Send button for the chat form ---
// Upstream llama.cpp WebUI bug: ChatForm passes canSend={canSubmit} but
// ChatFormActions reads its own canSubmit prop, which no caller ever passes
// (always false). With an audio-capable model (hasAudioModality=true) the
// submit button is therefore PERMANENTLY replaced by the record (mic)
// button (shouldShowRecordButton = hasAudioModality && !canSubmit &&
// !hasAudioAttachments && autoMicOnEmpty). On a phone there is then no way
// to send typed text at all — the user had to attach a voice recording to
// make the Send button appear. We inject our own send button next to the
// mic/submit cluster; it submits the real form, so the WebUI's own
// validation (canSubmit from its state) still applies. The mic stays.
(function () {
  var st = document.createElement("style");
  st.textContent = "#ts-send-btn{display:inline-flex;align-items:center;justify-content:center;width:36px;height:36px;border-radius:9999px;border:0;background:#245245;color:#fff;cursor:pointer;flex:none;padding:0;margin-left:2px}"
    + "#ts-send-btn:disabled{opacity:.35;cursor:default}"
    + "#ts-send-btn svg{width:18px;height:18px}";
  document.head.appendChild(st);

  function srLabel(btn) {
    var sr = btn.querySelector(".sr-only");
    return sr ? sr.textContent.trim() : "";
  }

  function findAnchor(form) {
    var btns = form.querySelectorAll("button");
    for (var i = 0; i < btns.length; i++) {
      if (/^(Start recording|Stop recording|Send|Stop)$/.test(srLabel(btns[i]))) {
        var el = btns[i];
        while (el.parentElement && !/items-center/.test(String(el.parentElement.className || "")) && el.parentElement !== form) {
          el = el.parentElement;
        }
        return el;
      }
    }
    return null;
  }

  // --- Wake-safe send queue (2026-12-28) ---
  // After an idle unload, the WebUI's own probes can fail before the chat
  // POST is ever issued, so a message typed into an already-open tab may
  // silently never be sent. We (1) kick the wake as soon as the user starts
  // typing / returns to the tab, and (2) if Send is pressed while the model
  // is still waking, queue the intent and fire requestSubmit() the moment
  // the status poll reports the model ready — the text is never lost.
  var pendingSend = false;
  var lastWakeKick = 0;
  function kickWake() {
    var now = Date.now();
    if (now - lastWakeKick < 5000) return;
    lastWakeKick = now;
    try { fetch("/tsumugi/api/wake", { method: "POST" }).catch(function () {}); } catch (e) {}
  }
  function wakeToast(msg) {
    var t = document.createElement("div");
    t.className = "ts-toast";
    t.textContent = msg;
    document.body.appendChild(t);
    setTimeout(function () { t.remove(); }, 5000);
  }
  document.addEventListener("focusin", function (e) {
    if (window.__tsLlamaReady === false && e.target && e.target.tagName === "TEXTAREA") kickWake();
  }, true);
  document.addEventListener("visibilitychange", function () {
    if (!document.hidden && window.__tsLlamaReady === false) kickWake();
  });

  function syncSendBtn() {
    var form = document.querySelector("form.conversation-chat-form");
    if (!form) return;
    var ta = form.querySelector("textarea");
    if (ta && !ta.getAttribute("enterkeyhint")) ta.setAttribute("enterkeyhint", "send");
    if (pendingSend) {
      if (!ta || !ta.value.trim()) { pendingSend = false; }
      else if (window.__tsLlamaReady) {
        pendingSend = false;
        form.requestSubmit();
        return;
      } else { kickWake(); }
    }
    var btn = document.getElementById("ts-send-btn");
    // If the native submit button exists (e.g. an attachment is present),
    // step aside to avoid a duplicate.
    if (form.querySelector('button[type="submit"]')) {
      if (btn) btn.style.display = "none";
      return;
    }
    if (!btn) {
      var anchor = findAnchor(form);
      if (!anchor || !anchor.parentElement) return;
      btn = document.createElement("button");
      btn.id = "ts-send-btn";
      btn.type = "button";
      btn.title = "送信";
      btn.setAttribute("aria-label", "送信");
      btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>';
      btn.addEventListener("click", function () {
        if (window.__tsLlamaReady === false) {
          // Model is waking: do NOT submit into a half-dead UI state.
          // Queue it; syncSendBtn fires requestSubmit() once ready.
          pendingSend = true;
          kickWake();
          wakeToast("紡を起こしています… 起きたら自動で送ります");
          return;
        }
        var f = document.querySelector("form.conversation-chat-form");
        if (f) f.requestSubmit();
      });
      anchor.parentElement.insertBefore(btn, anchor.nextSibling);
    }
    btn.style.display = "";
    var hasText = !!(ta && ta.value.trim().length > 0);
    var hasAtt = /\.(webm|mp3|wav|m4a|mp4|png|jpe?g|webp|gif)\b/i.test(form.innerText || "");
    var generating = Array.prototype.some.call(form.querySelectorAll("button"), function (b) { return srLabel(b) === "Stop"; });
    btn.disabled = generating || (!hasText && !hasAtt);
  }

  setInterval(syncSendBtn, 700);
  document.addEventListener("input", function (e) {
    if (window.__tsLlamaReady === false && e.target && e.target.tagName === "TEXTAREA") kickWake();
    setTimeout(syncSendBtn, 60);
  }, true);
  document.addEventListener("DOMContentLoaded", syncSendBtn);
})();

// --- Chat nav + collapsible memory bar + edit-input contrast (2026-12-28) ---
// (a) The full-width memory bar covered the standard WebUI's top-left
//     "Expand navigation" button (and the open sidebar's "Collapse"
//     button), so on a phone the conversation list / New chat could not
//     be reached at all. The bar is now collapsed by default behind a
//     small pill (top-right), and panel-provided chat buttons
//     (top-left, small screens) drive the WebUI's own navigation.
// (b) While the native sidebar is open on a small screen, all TSUMUGI
//     overlays step aside so every native control (New chat / Search /
//     Settings / Collapse) is fully visible and tappable.
// (c) The memory drawer's edit input had no color/background of its own:
//     in dark mode it rendered light text on a white UA background and
//     was unreadable. It now has explicit, scheme-aware colors.
(function () {
  var css = ""
    + "#tsumugi-bar{display:none !important}"
    + "#tsumugi-bar.ts-open{display:flex !important;top:54px !important;right:8px !important;left:auto !important;max-width:min(94vw,440px);max-height:62vh;overflow-y:auto}"
    + "@media (max-width:640px){#tsumugi-bar.ts-open{left:8px !important;right:8px !important;max-width:none}}"
    + "#ts-bar-pill{position:fixed;top:8px;right:8px;z-index:99991;display:inline-flex;align-items:center;gap:5px;height:38px;padding:0 12px;border-radius:9999px;border:1px solid #d7d2c8;background:rgba(255,255,255,0.95);color:#1f2421;font-family:'Noto Sans JP',system-ui,sans-serif;font-size:12.5px;font-weight:600;box-shadow:0 3px 14px rgba(0,0,0,0.12);cursor:pointer}"
    + "#ts-chat-nav{position:fixed;top:8px;left:8px;z-index:99991;display:flex;gap:6px}"
    + "@media (min-width:821px){#ts-chat-nav{display:none}}"
    + ".ts-navbtn{height:38px;padding:0 12px;border-radius:9999px;border:1px solid #d7d2c8;background:rgba(255,255,255,0.95);color:#1f2421;font-family:'Noto Sans JP',system-ui,sans-serif;font-size:12.5px;font-weight:600;box-shadow:0 3px 14px rgba(0,0,0,0.12);cursor:pointer}"
    + "@media(max-width:440px){#ts-chat-nav .ts-long{display:none}#ts-chat-nav{gap:4px}.ts-navbtn,#ts-bar-pill{padding:0 9px}}"
    + ".ts-navbtn:active{filter:brightness(0.94)}"
    + "@media (prefers-color-scheme: dark){#ts-bar-pill,.ts-navbtn{background:rgba(30,33,36,0.95);color:#eceae4;border-color:#3d434a}}"
    + "html.ts-sidebar-open #ts-chat-nav,html.ts-sidebar-open #ts-bar-pill,html.ts-sidebar-open #tsumugi-bar{opacity:0 !important;pointer-events:none !important}"
    + "#tsumugi-drawer .ts-edit input{background:#ffffff;color:#1f2421;caret-color:#1f2421}"
    + "#tsumugi-drawer .ts-edit input::placeholder{color:#6b655c;opacity:1}"
    + "@media (prefers-color-scheme: dark){#tsumugi-drawer .ts-edit input{background:#262a2e;color:#eceae4;border-color:#464d55;caret-color:#eceae4}#tsumugi-drawer .ts-edit input::placeholder{color:#9a958c}}";
  var st = document.createElement("style");
  st.textContent = css;
  document.head.appendChild(st);

  function nativeExpand() { return document.querySelector('button[aria-label="Expand navigation"]'); }
  function nativeCollapse() { return document.querySelector('button[aria-label="Collapse navigation"]'); }
  function sidebarOpen() { return !nativeExpand() && !!nativeCollapse(); }
  function findNewChatBtn() {
    var btns = document.querySelectorAll("button");
    for (var i = 0; i < btns.length; i++) {
      if ((btns[i].innerText || "").trim().indexOf("New chat") === 0) return btns[i];
    }
    return null;
  }

  function init() {
    var bar = document.getElementById("tsumugi-bar");
    if (!bar || document.getElementById("ts-bar-pill")) return !!document.getElementById("ts-bar-pill");

    var pill = document.createElement("button");
    pill.id = "ts-bar-pill";
    pill.type = "button";
    pill.setAttribute("aria-expanded", "false");
    pill.innerHTML = '<span style="color:#3d6b5e;font-weight:700;">紡</span><span>記憶 <span id="ts-pill-cnt">0</span>件</span><span id="ts-pill-search" style="display:none;color:#2563eb;font-weight:700;">🔍検索ON</span><span id="ts-pill-chev" aria-hidden="true">▾</span>';
    document.body.appendChild(pill);
    pill.addEventListener("click", function () {
      var open = bar.classList.toggle("ts-open");
      pill.setAttribute("aria-expanded", open ? "true" : "false");
      var chev = document.getElementById("ts-pill-chev");
      if (chev) chev.textContent = open ? "▴" : "▾";
    });

    var nav = document.createElement("div");
    nav.id = "ts-chat-nav";
    nav.innerHTML = '<button type="button" class="ts-navbtn" id="ts-nav-new" aria-label="新規チャット">＋ 新規<span class="ts-long">チャット</span></button>'
      + '<button type="button" class="ts-navbtn" id="ts-nav-list" aria-label="チャット一覧">☰ <span class="ts-long">チャット</span>一覧</button>';
    document.body.appendChild(nav);

    document.getElementById("ts-nav-list").addEventListener("click", function () {
      var e = nativeExpand();
      if (e) { e.click(); return; }
      var c = nativeCollapse();
      if (c) c.click();
    });
    document.getElementById("ts-nav-new").addEventListener("click", function () {
      if (sidebarOpen()) {
        var b = findNewChatBtn();
        if (b) b.click();
        return;
      }
      var e = nativeExpand();
      if (!e) {
        var b2 = findNewChatBtn();
        if (b2) b2.click();
        return;
      }
      e.click();
      var tries = 0;
      var iv = setInterval(function () {
        tries++;
        var nb = findNewChatBtn();
        if (nb) { clearInterval(iv); nb.click(); }
        else if (tries > 12) clearInterval(iv);
      }, 150);
    });

    setInterval(function () {
      var c = document.getElementById("ts-mem-cnt");
      var p = document.getElementById("ts-pill-cnt");
      if (c && p && p.textContent !== c.textContent) p.textContent = c.textContent;
      var narrow = window.matchMedia("(max-width: 820px)").matches;
      document.documentElement.classList.toggle("ts-sidebar-open", narrow && sidebarOpen());
    }, 600);
    return true;
  }

  var tries = 0;
  var iv = setInterval(function () {
    tries++;
    if (init() || tries > 40) clearInterval(iv);
  }, 300);
})();
