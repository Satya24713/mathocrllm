/**
 * INFINITEMATH — Offline Precision Mathematical Workstation
 * 4-Zone Architecture: Tab Bar + Vertical Tool Rail + Multi-Sheet Board/Scratchpad + Math Tape & Inspector
 */

(() => {
  "use strict";

  // ===================================================================
  // UTILITIES
  // ===================================================================
  let nextSeq = 1;
  const uid = (p = "id") => `${p}_${Date.now().toString(36)}_${nextSeq++}`;
  const deepClone = (v) => JSON.parse(JSON.stringify(v));

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(b) {
    if (!b || b <= 0) return "0 MB";
    if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
    if (b >= 1e6) return `${(b / 1e6).toFixed(0)} MB`;
    return `${(b / 1e3).toFixed(0)} KB`;
  }

  function formatTimeShort(ts) {
    const d = new Date(ts || Date.now());
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function cleanDisplayLatex(latex) {
    return String(latex ?? "").trim().replace(/\s*=\s*\??\s*$/, "").trim();
  }

  function renderLatexInto(el, latex, displayMode = false) {
    if (!el) return;
    const text = String(latex ?? "").trim();
    if (!text) {
      el.textContent = "";
      return;
    }
    if (window.katex) {
      try {
        window.katex.render(text, el, {
          throwOnError: false,
          displayMode,
          strict: false,
        });
        return;
      } catch (_err) {
        // Fallback to plain text
      }
    }
    el.textContent = text;
  }

  let toastTimer = null;
  function showToast(msg, ms = 2400) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, ms);
  }

  // ===================================================================
  // GEOMETRY & SHAPE HELPERS
  // ===================================================================
  function constrainShapeCoords(shape, x1, y1, x2, y2, shiftKey) {
    if (!shiftKey) return { x1, y1, x2, y2 };
    const dx = x2 - x1;
    const dy = y2 - y1;
    if (shape === "rect" || shape === "ellipse" || shape === "triangle") {
      const m = Math.max(Math.abs(dx), Math.abs(dy));
      return { x1, y1, x2: x1 + (dx < 0 ? -m : m), y2: y1 + (dy < 0 ? -m : m) };
    }
    if (shape === "line" || shape === "arrow") {
      const len = Math.hypot(dx, dy);
      if (len < 1) return { x1, y1, x2, y2 };
      const ang = Math.round(Math.atan2(dy, dx) / (Math.PI / 4)) * (Math.PI / 4);
      return { x1, y1, x2: x1 + Math.cos(ang) * len, y2: y1 + Math.sin(ang) * len };
    }
    return { x1, y1, x2, y2 };
  }

  function getElementBounds(el) {
    if (el.type === "image" || el.type === "answer") {
      return { x: el.x, y: el.y, w: Math.max(12, el.width || 60), h: Math.max(12, el.height || 30) };
    }
    if (el.type === "shape") {
      const pad = Math.max(6, (el.size || 3) * 0.5 + (el.shape === "arrow" || el.shape === "axes" ? 10 : 0));
      const minX = Math.min(el.x1, el.x2), maxX = Math.max(el.x1, el.x2);
      const minY = Math.min(el.y1, el.y2), maxY = Math.max(el.y1, el.y2);
      return { x: minX - pad, y: minY - pad, w: Math.max(8, maxX - minX + pad * 2), h: Math.max(8, maxY - minY + pad * 2) };
    }
    if (!el.points || !el.points.length) return { x: 0, y: 0, w: 0, h: 0 };
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of el.points) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
    const pad = (el.size || 3) * 0.5;
    return { x: minX - pad, y: minY - pad, w: Math.max(1, maxX - minX + pad * 2), h: Math.max(1, maxY - minY + pad * 2) };
  }

  function drawArrowHead(c, x1, y1, x2, y2, headLen) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    c.beginPath();
    c.moveTo(x2, y2);
    c.lineTo(x2 - headLen * Math.cos(ang - Math.PI / 6), y2 - headLen * Math.sin(ang - Math.PI / 6));
    c.moveTo(x2, y2);
    c.lineTo(x2 - headLen * Math.cos(ang + Math.PI / 6), y2 - headLen * Math.sin(ang + Math.PI / 6));
    c.stroke();
  }

  function drawShape(c, el, resolvedColor) {
    const x1 = el.x1, y1 = el.y1, x2 = el.x2, y2 = el.y2;
    const minX = Math.min(x1, x2), maxX = Math.max(x1, x2);
    const minY = Math.min(y1, y2), maxY = Math.max(y1, y2);
    const w = maxX - minX, h = maxY - minY;
    const lw = el.size || 3;
    const headLen = Math.max(10, lw * 3.8);

    c.save();
    c.strokeStyle = resolvedColor;
    c.fillStyle = resolvedColor;
    c.lineWidth = lw;
    c.lineCap = "round";
    c.lineJoin = "round";

    if (el.shape === "rect") {
      c.strokeRect(minX, minY, w, h);
    } else if (el.shape === "ellipse") {
      c.beginPath();
      c.ellipse(minX + w * 0.5, minY + h * 0.5, Math.max(1, w * 0.5), Math.max(1, h * 0.5), 0, 0, Math.PI * 2);
      c.stroke();
    } else if (el.shape === "line") {
      c.beginPath();
      c.moveTo(x1, y1);
      c.lineTo(x2, y2);
      c.stroke();
    } else if (el.shape === "arrow") {
      c.beginPath();
      c.moveTo(x1, y1);
      c.lineTo(x2, y2);
      c.stroke();
      drawArrowHead(c, x1, y1, x2, y2, headLen);
    } else if (el.shape === "triangle") {
      c.beginPath();
      c.moveTo(minX + w * 0.5, minY);
      c.lineTo(maxX, maxY);
      c.lineTo(minX, maxY);
      c.closePath();
      c.stroke();
    } else if (el.shape === "axes") {
      const cx = minX + w * 0.5;
      const cy = minY + h * 0.5;
      c.beginPath();
      c.moveTo(minX, cy); c.lineTo(maxX, cy);
      c.moveTo(cx, maxY); c.lineTo(cx, minY);
      c.stroke();
      const ah = Math.max(8, lw * 3.2);
      drawArrowHead(c, minX, cy, maxX, cy, ah);
      drawArrowHead(c, cx, maxY, cx, minY, ah);
      // Subtle tick marks
      const tickStep = Math.max(20, Math.min(w, h) * 0.16);
      const tickLen = Math.max(3, lw * 1.4);
      c.lineWidth = Math.max(1, lw * 0.6);
      c.beginPath();
      for (let tx = tickStep; tx < w * 0.44; tx += tickStep) {
        c.moveTo(cx + tx, cy - tickLen); c.lineTo(cx + tx, cy + tickLen);
        c.moveTo(cx - tx, cy - tickLen); c.lineTo(cx - tx, cy + tickLen);
      }
      for (let ty = tickStep; ty < h * 0.44; ty += tickStep) {
        c.moveTo(cx - tickLen, cy + ty); c.lineTo(cx + tickLen, cy + ty);
        c.moveTo(cx - tickLen, cy - ty); c.lineTo(cx + tickLen, cy - ty);
      }
      c.stroke();
    }
    c.restore();
  }

  function shapeDistanceAt(el, px, py) {
    const x1 = el.x1, y1 = el.y1, x2 = el.x2, y2 = el.y2;
    const minX = Math.min(x1, x2), maxX = Math.max(x1, x2);
    const minY = Math.min(y1, y2), maxY = Math.max(y1, y2);
    const w = maxX - minX, h = maxY - minY;
    if (el.shape === "line" || el.shape === "arrow") {
      return distToSegment(px, py, x1, y1, x2, y2);
    }
    if (el.shape === "rect") {
      return Math.min(
        distToSegment(px, py, minX, minY, maxX, minY),
        distToSegment(px, py, maxX, minY, maxX, maxY),
        distToSegment(px, py, maxX, maxY, minX, maxY),
        distToSegment(px, py, minX, maxY, minX, minY)
      );
    }
    if (el.shape === "triangle") {
      const tx = minX + w * 0.5;
      return Math.min(
        distToSegment(px, py, tx, minY, maxX, maxY),
        distToSegment(px, py, maxX, maxY, minX, maxY),
        distToSegment(px, py, minX, maxY, tx, minY)
      );
    }
    if (el.shape === "axes") {
      const cx = minX + w * 0.5, cy = minY + h * 0.5;
      return Math.min(
        distToSegment(px, py, minX, cy, maxX, cy),
        distToSegment(px, py, cx, maxY, cx, minY)
      );
    }
    if (el.shape === "ellipse") {
      const rx = Math.max(1, w * 0.5), ry = Math.max(1, h * 0.5);
      const cx = minX + rx, cy = minY + ry;
      const nx = (px - cx) / rx, ny = (py - cy) / ry;
      const d = Math.hypot(nx, ny);
      if (d === 0) return Math.min(rx, ry);
      return Math.abs(d - 1) * Math.min(rx, ry);
    }
    return Infinity;
  }

  function hslToHex(h, s, l) {
    const sat = s / 100, lig = l / 100;
    const k = (n) => (n + h / 30) % 12;
    const a = sat * Math.min(lig, 1 - lig);
    const f = (n) => lig - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)));
    const toHex = (x) => Math.round(x * 255).toString(16).padStart(2, "0");
    return `#${toHex(f(0))}${toHex(f(8))}${toHex(f(4))}`;
  }

  function latexToPlainApprox(latex) {
    let s = String(latex || "");
    // Handle nested \frac{a}{b} with brace-depth scanning so we never drop "/"
    for (let pass = 0; pass < 4; pass++) {
      const idx = s.indexOf("\\frac{");
      if (idx === -1) break;
      let d1 = 1, i = idx + 6;
      while (i < s.length && d1 > 0) {
        if (s[i] === "{") d1 += 1;
        else if (s[i] === "}") d1 -= 1;
        i += 1;
      }
      if (d1 !== 0 || s[i] !== "{") break;
      const num = s.slice(idx + 6, i - 1);
      let d2 = 1, j = i + 1;
      while (j < s.length && d2 > 0) {
        if (s[j] === "{") d2 += 1;
        else if (s[j] === "}") d2 -= 1;
        j += 1;
      }
      if (d2 !== 0) break;
      const den = s.slice(i + 1, j - 1);
      s = `${s.slice(0, idx)}(${num})/(${den})${s.slice(j)}`;
    }
    return s
      .replace(/\\sqrt\{([^{}]+)\}/g, "√($1)")
      .replace(/\\quad\s*\\text\{\s*or\s*\}\s*\\quad/gi, " or ")
      .replace(/\\text\{([^{}]*)\}/g, "$1")
      .replace(/\\left|\\right|\\cdot/g, "")
      .replace(/\\pm/g, "±")
      .replace(/\\times/g, "×")
      .replace(/\\infty/g, "∞")
      .replace(/\\pi/g, "π")
      .replace(/\\[a-zA-Z]+/g, "")
      .replace(/[{}]/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function getGroupBounds(list) {
    if (!list.length) return null;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const el of list) {
      const b = getElementBounds(el);
      minX = Math.min(minX, b.x);
      minY = Math.min(minY, b.y);
      maxX = Math.max(maxX, b.x + b.w);
      maxY = Math.max(maxY, b.y + b.h);
    }
    return { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
  }

  function rectsIntersect(a, b) {
    return a.x <= b.x + b.w && a.x + a.w >= b.x && a.y <= b.y + b.h && a.y + a.h >= b.y;
  }

  function pointInRect(px, py, r, pad = 0) {
    return px >= r.x - pad && px <= r.x + r.w + pad && py >= r.y - pad && py <= r.y + r.h + pad;
  }

  function rectCenter(r) {
    return { x: r.x + r.w * 0.5, y: r.y + r.h * 0.5 };
  }

  function rectIoU(a, b) {
    const ix1 = Math.max(a.x, b.x);
    const iy1 = Math.max(a.y, b.y);
    const ix2 = Math.min(a.x + a.w, b.x + b.w);
    const iy2 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
    if (inter <= 0) return 0;
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  function distToSegment(px, py, ax, ay, bx, by) {
    const dx = bx - ax, dy = by - ay;
    const lenSq = dx * dx + dy * dy;
    if (lenSq === 0) return Math.hypot(px - ax, py - ay);
    const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq));
    return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
  }

  function eraseStrokeAt(stroke, ex, ey, radius) {
    const pts = stroke.points;
    if (!pts || !pts.length) return { changed: false, pieces: [] };
    const r = radius + (stroke.size || 3) * 0.5;
    if (pts.length === 1) {
      return Math.hypot(pts[0].x - ex, pts[0].y - ey) <= r
        ? { changed: true, pieces: [] }
        : { changed: false, pieces: [stroke] };
    }
    let changed = false;
    const runs = [];
    let curr = [];
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const hit = Math.hypot(p.x - ex, p.y - ey) <= r ||
        (i > 0 && distToSegment(ex, ey, pts[i - 1].x, pts[i - 1].y, p.x, p.y) <= r);
      if (hit) {
        changed = true;
        if (curr.length > 0) { runs.push(curr); curr = []; }
      } else {
        curr.push(p);
      }
    }
    if (curr.length > 0) runs.push(curr);
    if (!changed) return { changed: false, pieces: [stroke] };
    return {
      changed: true,
      pieces: runs.filter((run) => run.length >= 2).map((run) => ({
        id: uid("st"),
        type: "stroke",
        size: stroke.size || 3,
        color: stroke.color || "auto",
        points: run,
      })),
    };
  }

  function drawSmoothStroke(ctx, stroke, resolvedColor) {
    const pts = stroke.points;
    if (!pts || !pts.length) return;
    ctx.save();
    ctx.strokeStyle = resolvedColor;
    ctx.fillStyle = resolvedColor;
    ctx.lineWidth = stroke.size || 3;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (pts.length === 1) {
      ctx.beginPath();
      ctx.arc(pts[0].x, pts[0].y, (stroke.size || 3) * 0.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      return;
    }
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    if (pts.length === 2) {
      ctx.lineTo(pts[1].x, pts[1].y);
    } else {
      for (let i = 1; i < pts.length - 1; i++) {
        const mx = (pts[i].x + pts[i + 1].x) * 0.5;
        const my = (pts[i].y + pts[i + 1].y) * 0.5;
        ctx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
      }
      ctx.lineTo(pts[pts.length - 1].x, pts[pts.length - 1].y);
    }
    ctx.stroke();
    ctx.restore();
  }

  const imageCache = new Map();
  function getLoadedImage(dataUrl, onLoad) {
    let entry = imageCache.get(dataUrl);
    if (entry) return entry.img.complete ? entry.img : null;
    const img = new Image();
    imageCache.set(dataUrl, { img });
    img.onload = () => onLoad && onLoad();
    img.src = dataUrl;
    return img.complete ? img : null;
  }

  // ===================================================================
  // MULTI-SHEET STATE
  // ===================================================================
  function createSheet(type = "board", title = null) {
    const num = state.sheets.length + 1;
    const label = title || (type === "board" ? `Sheet ${num} • Board` : `Sheet ${num} • Scratchpad`);
    return {
      id: uid("sh"),
      title: label,
      type, // "board" | "scratchpad"
      // Board state
      panX: 0,
      panY: 0,
      zoom: 1.0,
      elements: [],
      undoStack: [],
      redoStack: [],
      selectedIds: new Set(),
      // Solved equations (Math Tape for both Board inline tags & Scratchpad cards)
      entries: [], // { id, sourceType, cardId?, sourceRect?, sourceIds?, status, operation, latex, exactLatex, approx, steps, engineLabel, error, timestamp }
      selectedEntryId: null,
      // Scratchpad cards
      cards: [],
    };
  }

  function clampDrawerWidth(w) {
    return Math.max(260, Math.min(580, Math.round(w || 340)));
  }

  const state = {
    theme: localStorage.getItem("infinitemath_theme") === "light" ? "light" : "dark",
    paperStyle: localStorage.getItem("infinitemath_paper") || "grid", // "grid" | "ruled" | "blank"
    tool: "pen", // "pen" | "eraser" | "select" | "pan" | "shape" | "solve"
    shapeType: "rect", // "rect" | "ellipse" | "line" | "arrow" | "triangle" | "axes"
    penWeight: 3,
    inkChoice: "auto",
    inkHue: 38,
    eraserRadiusPx: 18,
    inspectorOpen: true,
    drawerWidth: clampDrawerWidth(parseInt(localStorage.getItem("infinitemath_drawer_width"), 10) || 340),
    spacePanActive: false,
    sheets: [],
    activeSheetId: null,
    modelsStatus: null,
    downloadSse: null,
    downloadPollTimer: null,
  };

  function getActiveSheet() {
    return state.sheets.find((s) => s.id === state.activeSheetId) || state.sheets[0] || null;
  }

  function getThemeToken(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }

  function resolveStrokeColor(choice) {
    if (!choice || choice === "auto") {
      return getThemeToken("--ink-default", state.theme === "light" ? "#18181b" : "#f8fafc");
    }
    return choice;
  }

  function isQwenInstalled() {
    return Boolean(
      state.modelsStatus?.models?.some(
        (m) => (m.id === "qwen_repair" || m.id === "qwen_math" || m.role === "repair") && Boolean(m.installed)
      )
    );
  }

  // DOM References
  const studioShell = document.getElementById("studio-shell");
  const tabStrip = document.getElementById("tab-strip");
  const tabAddBtn = document.getElementById("tab-add-btn");
  const newSheetPopover = document.getElementById("new-sheet-popover");
  const fileMenuBtn = document.getElementById("file-menu-btn");
  const filePopover = document.getElementById("file-popover");
  const inkBtn = document.getElementById("ink-btn");
  const inkPopover = document.getElementById("ink-popover");
  const inkDotIndicator = document.getElementById("ink-dot-indicator");
  const strokeWidthSlider = document.getElementById("stroke-width-slider");
  const strokeWidthValue = document.getElementById("stroke-width-value");
  const inkHueSlider = document.getElementById("ink-hue-slider");
  const hueValue = document.getElementById("hue-value");
  const inkCustomColor = document.getElementById("ink-custom-color");
  const inkHexValue = document.getElementById("ink-hex-value");
  const toolShapeBtn = document.getElementById("tool-shape");
  const shapesPopover = document.getElementById("shapes-popover");
  const drawerResizeHandle = document.getElementById("drawer-resize-handle");
  const inspectorDrawer = document.getElementById("inspector-drawer");
  const boardStage = document.getElementById("board-stage");
  const canvasEl = document.getElementById("infinite-canvas");
  const ctx = canvasEl.getContext("2d");
  const eraserCursorEl = document.getElementById("eraser-cursor");
  const emptyHintEl = document.getElementById("canvas-empty-hint");
  const inlineTagsLayer = document.getElementById("inline-tags-layer");
  const selActionsEl = document.getElementById("selection-actions");
  const undoBtn = document.getElementById("board-undo-btn");
  const redoBtn = document.getElementById("board-redo-btn");
  const zoomResetBtn = document.getElementById("zoom-reset-btn");
  const scratchpadView = document.getElementById("scratchpad-view");
  const scratchpadTitle = document.getElementById("scratchpad-sheet-title");
  const scratchpadCardsEl = document.getElementById("scratchpad-cards");
  const inspectorToggleBtn = document.getElementById("inspector-toggle-btn");
  const inspectorSelected = document.getElementById("inspector-selected");
  const inspectorEmpty = document.getElementById("inspector-empty");
  const inspOpLabel = document.getElementById("insp-op-label");
  const inspEngineTag = document.getElementById("insp-engine-tag");
  const inspExpr = document.getElementById("insp-expr");
  const inspAnswer = document.getElementById("insp-answer");
  const inspApprox = document.getElementById("insp-approx");
  const inspLatexInput = document.getElementById("insp-latex-input");
  const inspQwenBtn = document.getElementById("insp-qwen-btn");
  const inspInstallQwenBtn = document.getElementById("insp-install-qwen-btn");
  const inspSteps = document.getElementById("insp-steps");
  const tapeSection = document.getElementById("tape-section");
  const tapeCount = document.getElementById("tape-count");
  const tapeList = document.getElementById("tape-list");
  const clearModal = document.getElementById("clear-modal");
  const clearModalTitle = document.getElementById("clear-modal-title");
  const clearModalDesc = document.getElementById("clear-modal-desc");
  const clearCancelBtn = document.getElementById("clear-cancel-btn");
  const clearContinueBtn = document.getElementById("clear-continue-btn");
  let confirmAction = null;
  const modelModal = document.getElementById("model-modal");
  const openProjectInput = document.getElementById("open-project-input");
  const importImageInput = document.getElementById("import-image-input");

  // ===================================================================
  // THEME, PAPER STYLE, FULLSCREEN & INSPECTOR
  // ===================================================================
  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    try { localStorage.setItem("infinitemath_theme", state.theme); } catch (_e) {}
    document.getElementById("theme-toggle-btn").title =
      state.theme === "dark" ? "Switch to Drafting Paper (Light)" : "Switch to Obsidian Studio (Dark)";
    updateInkIndicator();
    scheduleBoardRender();
    redrawActiveScratchpad();
  }

  function applyPaperStyle(style) {
    state.paperStyle = ["grid", "ruled", "blank"].includes(style) ? style : "grid";
    try { localStorage.setItem("infinitemath_paper", state.paperStyle); } catch (_e) {}
    boardStage.setAttribute("data-paper", state.paperStyle);
    scratchpadView.setAttribute("data-paper", state.paperStyle);
    scratchpadCardsEl.querySelectorAll(".sp-card-wrap").forEach((w) => w.setAttribute("data-paper", state.paperStyle));

    const btn = document.getElementById("paper-style-btn");
    const labels = { grid: "Engineering Grid", ruled: "Ruled Lines", blank: "Blank" };
    btn.title = `Paper Style: ${labels[state.paperStyle]} (click to cycle)`;
    btn.querySelector(".paper-icon-grid").toggleAttribute("hidden", state.paperStyle !== "grid");
    btn.querySelector(".paper-icon-ruled").toggleAttribute("hidden", state.paperStyle !== "ruled");
    btn.querySelector(".paper-icon-blank").toggleAttribute("hidden", state.paperStyle !== "blank");
    scheduleBoardRender();
  }

  function updateInkIndicator() {
    const resolved = resolveStrokeColor(state.inkChoice);
    inkDotIndicator.style.backgroundColor = resolved;
    const dotSize = Math.max(10, Math.min(20, 8 + state.penWeight * 0.9));
    inkDotIndicator.style.width = `${dotSize}px`;
    inkDotIndicator.style.height = `${dotSize}px`;
    if (strokeWidthSlider) strokeWidthSlider.value = String(state.penWeight);
    if (strokeWidthValue) strokeWidthValue.textContent = `${state.penWeight}px`;
    document.querySelectorAll(".weight-btn").forEach((x) => {
      x.classList.toggle("active", parseInt(x.dataset.weight, 10) === state.penWeight);
    });
    if (inkHexValue) {
      inkHexValue.textContent = state.inkChoice === "auto" ? "AUTO" : state.inkChoice.toUpperCase();
    }
    if (inkCustomColor && state.inkChoice !== "auto" && /^#[0-9a-f]{6}$/i.test(state.inkChoice)) {
      inkCustomColor.value = state.inkChoice;
    }
    if (inkHueSlider) inkHueSlider.value = String(state.inkHue);
    if (hueValue) hueValue.textContent = `${state.inkHue}°`;
  }

  function applyDrawerWidth(px) {
    const w = clampDrawerWidth(px);
    state.drawerWidth = w;
    studioShell.style.setProperty("--drawer-width", `${w}px`);
    try { localStorage.setItem("infinitemath_drawer_width", String(w)); } catch (_e) {}
  }

  function setInspectorOpen(open) {
    state.inspectorOpen = Boolean(open);
    studioShell.classList.toggle("inspector-collapsed", !state.inspectorOpen);
    inspectorToggleBtn.classList.toggle("active", state.inspectorOpen);
    requestAnimationFrame(() => {
      resizeBoardCanvas();
      redrawActiveScratchpad();
    });
  }

  async function toggleFullscreen() {
    if (window.pywebview?.api?.toggle_fullscreen) {
      try {
        const fs = await window.pywebview.api.toggle_fullscreen();
        studioShell.classList.toggle("is-fullscreen", Boolean(fs));
        setTimeout(() => { resizeBoardCanvas(); redrawActiveScratchpad(); }, 80);
        setTimeout(() => { resizeBoardCanvas(); redrawActiveScratchpad(); }, 280);
      } catch (_err) {}
      return;
    }
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  }

  document.addEventListener("fullscreenchange", () => {
    studioShell.classList.toggle("is-fullscreen", Boolean(document.fullscreenElement));
    setTimeout(() => { resizeBoardCanvas(); redrawActiveScratchpad(); }, 60);
    setTimeout(() => { resizeBoardCanvas(); redrawActiveScratchpad(); }, 250);
  });

  function closeAllPopovers() {
    newSheetPopover.hidden = true;
    filePopover.hidden = true;
    inkPopover.hidden = true;
    if (shapesPopover) shapesPopover.hidden = true;
    tabAddBtn.setAttribute("aria-expanded", "false");
    fileMenuBtn.setAttribute("aria-expanded", "false");
    inkBtn.setAttribute("aria-expanded", "false");
    if (toolShapeBtn) toolShapeBtn.setAttribute("aria-expanded", "false");
  }

  // ===================================================================
  // MULTI-SHEET TABS
  // ===================================================================
  function addSheet(type = "board") {
    const sheet = createSheet(type);
    if (type === "scratchpad") {
      sheet.cards.push(createScratchpadCard());
    }
    state.sheets.push(sheet);
    activateSheet(sheet.id);
    closeAllPopovers();
  }

  function closeSheet(sheetId) {
    if (state.sheets.length <= 1) {
      showToast("At least one sheet must remain open.");
      return;
    }
    const idx = state.sheets.findIndex((s) => s.id === sheetId);
    if (idx < 0) return;
    state.sheets.splice(idx, 1);
    if (state.activeSheetId === sheetId) {
      const next = state.sheets[Math.max(0, idx - 1)];
      activateSheet(next.id);
    } else {
      renderTabStrip();
    }
  }

  function activateSheet(sheetId) {
    state.activeSheetId = sheetId;
    const sheet = getActiveSheet();
    if (!sheet) return;
    renderTabStrip();

    const isBoard = sheet.type === "board";
    boardStage.hidden = !isBoard;
    scratchpadView.hidden = isBoard;
    eraserCursorEl.hidden = true;

    if (isBoard) {
      resizeBoardCanvas();
      rebuildInlineAnswerTags();
      scheduleBoardRender();
      updateHistoryButtons();
    } else {
      scratchpadTitle.textContent = sheet.title;
      if (sheet.cards.length === 0) sheet.cards.push(createScratchpadCard());
      renderScratchpadCards();
    }
    renderInspector();
  }

  function renderTabStrip() {
    tabStrip.innerHTML = "";
    for (const sheet of state.sheets) {
      const tab = document.createElement("div");
      tab.className = `sheet-tab${sheet.id === state.activeSheetId ? " active" : ""}`;
      tab.setAttribute("role", "tab");
      tab.setAttribute("aria-selected", String(sheet.id === state.activeSheetId));

      const label = document.createElement("span");
      label.className = "sheet-tab-label";
      label.textContent = sheet.title;
      label.title = `${sheet.title} (double-click to rename)`;
      label.addEventListener("dblclick", (e) => {
        e.stopPropagation();
        startTabRename(tab, sheet);
      });
      tab.appendChild(label);

      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "sheet-tab-close";
      closeBtn.title = "Close sheet";
      closeBtn.setAttribute("aria-label", `Close ${sheet.title}`);
      closeBtn.textContent = "×";
      closeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        closeSheet(sheet.id);
      });
      tab.appendChild(closeBtn);

      tab.addEventListener("click", () => {
        if (sheet.id !== state.activeSheetId) activateSheet(sheet.id);
      });
      tabStrip.appendChild(tab);
    }
  }

  function startTabRename(tabEl, sheet) {
    const label = tabEl.querySelector(".sheet-tab-label");
    if (!label) return;
    const input = document.createElement("input");
    input.type = "text";
    input.className = "sheet-tab-rename";
    input.value = sheet.title;
    label.replaceWith(input);
    input.focus();
    input.select();

    const commit = () => {
      const val = input.value.trim();
      if (val) sheet.title = val;
      if (sheet.type === "scratchpad" && sheet.id === state.activeSheetId) {
        scratchpadTitle.textContent = sheet.title;
      }
      renderTabStrip();
    };
    input.addEventListener("blur", commit);
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); input.blur(); }
      if (e.key === "Escape") { input.value = sheet.title; input.blur(); }
    });
  }

  // ===================================================================
  // ZONE C1: INFINITE BOARD (Engineering Grid + Inline Teal Answer Tags)
  // ===================================================================
  function screenToWorld(sheet, sx, sy) {
    return { x: (sx - sheet.panX) / sheet.zoom, y: (sy - sheet.panY) / sheet.zoom };
  }

  function worldToScreen(sheet, wx, wy) {
    return { x: wx * sheet.zoom + sheet.panX, y: wy * sheet.zoom + sheet.panY };
  }

  function pushBoardUndo(sheet) {
    sheet.undoStack.push(deepClone(sheet.elements));
    if (sheet.undoStack.length > 60) sheet.undoStack.shift();
    sheet.redoStack = [];
    updateHistoryButtons();
  }

  function updateHistoryButtons() {
    const sheet = getActiveSheet();
    const isBoard = sheet && sheet.type === "board";
    undoBtn.disabled = !isBoard || sheet.undoStack.length === 0;
    redoBtn.disabled = !isBoard || sheet.redoStack.length === 0;
  }

  function boardUndo() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board" || !sheet.undoStack.length) return;
    sheet.redoStack.push(deepClone(sheet.elements));
    sheet.elements = sheet.undoStack.pop();
    sheet.selectedIds.clear();
    pruneOrphanedEntries(sheet);
    scheduleBoardRender();
    updateHistoryButtons();
    renderInspector();
  }

  function boardRedo() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board" || !sheet.redoStack.length) return;
    sheet.undoStack.push(deepClone(sheet.elements));
    sheet.elements = sheet.redoStack.pop();
    sheet.selectedIds.clear();
    pruneOrphanedEntries(sheet);
    scheduleBoardRender();
    updateHistoryButtons();
    renderInspector();
  }

  function resizeBoardCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const rect = boardStage.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    const tw = Math.round(w * dpr);
    const th = Math.round(h * dpr);
    if (canvasEl.width !== tw || canvasEl.height !== th) {
      canvasEl.width = tw;
      canvasEl.height = th;
      canvasEl.style.width = `${w}px`;
      canvasEl.style.height = `${h}px`;
    }
    scheduleBoardRender();
  }

  function drawPaperBackground(sheet, w, h) {
    if (state.paperStyle === "blank") return;

    const minorColor = getThemeToken("--grid-minor", "rgba(255,255,255,0.035)");
    const majorColor = getThemeToken("--grid-major", "rgba(255,255,255,0.075)");

    let minor = 24 * sheet.zoom;
    while (minor < 14) minor *= 2;
    while (minor > 56) minor /= 2;
    const major = minor * 5;

    ctx.save();
    if (state.paperStyle === "ruled") {
      const spacing = Math.max(18, 32 * sheet.zoom);
      const oy = ((sheet.panY % spacing) + spacing) % spacing;
      ctx.strokeStyle = majorColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let y = oy; y < h; y += spacing) {
        const py = Math.round(y) + 0.5;
        ctx.moveTo(0, py);
        ctx.lineTo(w, py);
      }
      ctx.stroke();
      ctx.restore();
      return;
    }

    // Engineering grid: 24px minor / 120px major
    const oxMinor = ((sheet.panX % minor) + minor) % minor;
    const oyMinor = ((sheet.panY % minor) + minor) % minor;
    ctx.strokeStyle = minorColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = oxMinor; x < w; x += minor) {
      const px = Math.round(x) + 0.5;
      ctx.moveTo(px, 0); ctx.lineTo(px, h);
    }
    for (let y = oyMinor; y < h; y += minor) {
      const py = Math.round(y) + 0.5;
      ctx.moveTo(0, py); ctx.lineTo(w, py);
    }
    ctx.stroke();

    const oxMajor = ((sheet.panX % major) + major) % major;
    const oyMajor = ((sheet.panY % major) + major) % major;
    ctx.strokeStyle = majorColor;
    ctx.beginPath();
    for (let x = oxMajor; x < w; x += major) {
      const px = Math.round(x) + 0.5;
      ctx.moveTo(px, 0); ctx.lineTo(px, h);
    }
    for (let y = oyMajor; y < h; y += major) {
      const py = Math.round(y) + 0.5;
      ctx.moveTo(0, py); ctx.lineTo(w, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  let renderPending = false;
  function scheduleBoardRender() {
    if (renderPending) return;
    renderPending = true;
    requestAnimationFrame(() => {
      renderPending = false;
      renderBoardCanvas();
    });
  }

  function getHandlePositions(bounds) {
    return [
      { id: "nw", x: bounds.x, y: bounds.y },
      { id: "ne", x: bounds.x + bounds.w, y: bounds.y },
      { id: "sw", x: bounds.x, y: bounds.y + bounds.h },
      { id: "se", x: bounds.x + bounds.w, y: bounds.y + bounds.h },
    ];
  }

  function renderBoardCanvas() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board") return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvasEl.width / dpr;
    const h = canvasEl.height / dpr;
    if (w <= 0 || h <= 0) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    drawPaperBackground(sheet, w, h);

    const amber = getThemeToken("--accent-brand", "#f59e0b");
    const amberSoft = getThemeToken("--selection-fill", "rgba(245,158,11,0.06)");

    ctx.save();
    ctx.translate(sheet.panX, sheet.panY);
    ctx.scale(sheet.zoom, sheet.zoom);

    for (const el of sheet.elements) {
      if (el.type === "stroke") {
        drawSmoothStroke(ctx, el, resolveStrokeColor(el.color));
      } else if (el.type === "shape") {
        drawShape(ctx, el, resolveStrokeColor(el.color));
      } else if (el.type === "image") {
        const img = getLoadedImage(el.dataUrl, () => scheduleBoardRender());
        if (img) ctx.drawImage(img, el.x, el.y, el.width, el.height);
      }
      // el.type === "answer" renders via crisp zoom-synced KaTeX overlay
    }

    if (interaction.activeStroke) {
      drawSmoothStroke(ctx, interaction.activeStroke, resolveStrokeColor(interaction.activeStroke.color));
    }
    if (interaction.activeShape) {
      drawShape(ctx, interaction.activeShape, resolveStrokeColor(interaction.activeShape.color));
    }

    // Only show dashed amber box while loading or briefly fading out right after solve
    const now = performance.now();
    let keepAnimatingFade = false;
    for (const entry of sheet.entries) {
      if (entry.sourceType !== "board" || !entry.sourceRect) continue;
      let alpha = 0;
      if (entry.status === "loading") {
        alpha = 1;
      } else if (entry.fadeEnd && entry.fadeEnd > now) {
        alpha = Math.max(0, (entry.fadeEnd - now) / 420);
        keepAnimatingFade = true;
      }
      if (alpha > 0.01) {
        const sr = entry.sourceRect;
        const pad = 10 / sheet.zoom;
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = amberSoft;
        ctx.strokeStyle = amber;
        ctx.lineWidth = 1.4 / sheet.zoom;
        ctx.setLineDash([6 / sheet.zoom, 4 / sheet.zoom]);
        roundRectPath(ctx, sr.x - pad, sr.y - pad, sr.w + pad * 2, sr.h + pad * 2, 10 / sheet.zoom);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }
    if (keepAnimatingFade) {
      scheduleBoardRender();
    }

    // Active drag marquee (Select or Solve)
    if (interaction.dragRect) {
      const dr = interaction.dragRect;
      const isSolve = interaction.mode === "solve";
      ctx.save();
      ctx.fillStyle = isSolve ? amberSoft : "rgba(139, 149, 165, 0.08)";
      ctx.strokeStyle = isSolve ? amber : getThemeToken("--text-muted", "#8b95a5");
      ctx.lineWidth = 1.4 / sheet.zoom;
      ctx.setLineDash([6 / sheet.zoom, 4 / sheet.zoom]);
      roundRectPath(ctx, dr.x, dr.y, dr.w, dr.h, 8 / sheet.zoom);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Selection bounding box & corner resize handles
    const selectedEls = sheet.elements.filter((el) => sheet.selectedIds.has(el.id));
    let selBounds = null;
    if (selectedEls.length > 0) {
      const raw = getGroupBounds(selectedEls);
      const pad = 8 / sheet.zoom;
      selBounds = { x: raw.x - pad, y: raw.y - pad, w: raw.w + pad * 2, h: raw.h + pad * 2 };
      ctx.save();
      ctx.strokeStyle = getThemeToken("--text-muted", "#8b95a5");
      ctx.fillStyle = "rgba(139, 149, 165, 0.06)";
      ctx.lineWidth = 1.3 / sheet.zoom;
      ctx.setLineDash([5 / sheet.zoom, 4 / sheet.zoom]);
      ctx.fillRect(selBounds.x, selBounds.y, selBounds.w, selBounds.h);
      ctx.strokeRect(selBounds.x, selBounds.y, selBounds.w, selBounds.h);
      ctx.setLineDash([]);
      const hs = 7 / sheet.zoom;
      const bg = getThemeToken("--bg-panel", "#171a21");
      for (const hp of getHandlePositions(selBounds)) {
        ctx.fillStyle = bg;
        ctx.fillRect(hp.x - hs / 2, hp.y - hs / 2, hs, hs);
        ctx.strokeRect(hp.x - hs / 2, hp.y - hs / 2, hs, hs);
      }
      ctx.restore();
    }

    ctx.restore();

    if (selBounds) {
      const rect = canvasEl.getBoundingClientRect();
      const tr = worldToScreen(sheet, selBounds.x + selBounds.w, selBounds.y);
      selActionsEl.style.left = `${rect.left + tr.x}px`;
      selActionsEl.style.top = `${rect.top + tr.y - 6}px`;
      selActionsEl.hidden = false;
    } else {
      selActionsEl.hidden = true;
    }

    zoomResetBtn.textContent = `${Math.round(sheet.zoom * 100)}%`;
    emptyHintEl.classList.toggle("hidden", sheet.elements.length > 0);
    positionInlineAnswerTags();
  }

  function roundRectPath(c, x, y, w, h, r) {
    const rr = Math.min(r, w * 0.5, h * 0.5);
    c.beginPath();
    c.moveTo(x + rr, y);
    c.arcTo(x + w, y, x + w, y + h, rr);
    c.arcTo(x + w, y + h, x, y + h, rr);
    c.arcTo(x, y + h, x, y, rr);
    c.arcTo(x, y, x + w, y, rr);
    c.closePath();
  }

  // Board pointer interactions
  const interaction = {
    mode: null,
    pointerId: null,
    startScreen: null,
    startWorld: null,
    startPan: null,
    activeStroke: null,
    activeShape: null,
    dragRect: null,
    eraseSnapshot: null,
    eraseMutated: false,
    moveStartElements: null,
    resizeHandle: null,
    resizeStartBounds: null,
  };

  function setTool(tool) {
    state.tool = tool;
    boardStage.setAttribute("data-tool", tool);
    document.querySelectorAll(".rail-btn[data-tool]").forEach((btn) => {
      const isActive = btn.dataset.tool === tool;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
    });
    const sheet = getActiveSheet();
    if (tool !== "select" && sheet) sheet.selectedIds.clear();
    eraserCursorEl.hidden = tool !== "eraser";
    updateBoardCursor();
    if (tool !== "shape") closeAllPopovers();
    scheduleBoardRender();
  }

  function updateBoardCursor(override = null) {
    if (override) { boardStage.setAttribute("data-cursor", override); return; }
    if (state.spacePanActive || state.tool === "pan") {
      boardStage.setAttribute("data-cursor", interaction.mode === "pan" ? "panning" : "pan");
    } else {
      boardStage.setAttribute("data-cursor", state.tool);
    }
  }

  function hitTestSelectionHandle(sheet, wp) {
    const selected = sheet.elements.filter((el) => sheet.selectedIds.has(el.id));
    if (!selected.length) return null;
    const raw = getGroupBounds(selected);
    const pad = 8 / sheet.zoom;
    const bounds = { x: raw.x - pad, y: raw.y - pad, w: raw.w + pad * 2, h: raw.h + pad * 2 };
    const hitR = 10 / sheet.zoom;
    for (const hp of getHandlePositions(bounds)) {
      if (Math.hypot(wp.x - hp.x, wp.y - hp.y) <= hitR) return { handle: hp.id, bounds };
    }
    if (pointInRect(wp.x, wp.y, bounds, 4 / sheet.zoom)) return { handle: "move", bounds };
    return null;
  }

  function hitTestElement(sheet, wp) {
    const tol = 8 / sheet.zoom;
    for (let i = sheet.elements.length - 1; i >= 0; i--) {
      const el = sheet.elements[i];
      if (el.type === "image" || el.type === "answer") {
        if (pointInRect(wp.x, wp.y, getElementBounds(el), 4 / sheet.zoom)) return el;
      } else if (el.type === "shape") {
        if (shapeDistanceAt(el, wp.x, wp.y) <= tol + (el.size || 3) * 0.6) return el;
      } else if (el.points) {
        for (let j = 0; j < el.points.length; j++) {
          const p = el.points[j];
          if (Math.hypot(wp.x - p.x, wp.y - p.y) <= tol + (el.size || 3) * 0.5) return el;
          if (j > 0 && distToSegment(wp.x, wp.y, el.points[j - 1].x, el.points[j - 1].y, p.x, p.y) <= tol + (el.size || 3) * 0.5) return el;
        }
      }
    }
    return null;
  }

  function normalizeRect(a, b) {
    return { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(b.x - a.x), h: Math.abs(b.y - a.y) };
  }

  function findIntersectingElementIds(sheet, worldRect) {
    const ids = [];
    for (const el of sheet.elements) {
      if (el.type === "answer") continue;
      if (rectsIntersect(getElementBounds(el), worldRect)) ids.push(el.id);
    }
    return ids;
  }

  function findOverlappingEntry(sheet, worldRect) {
    const nc = rectCenter(worldRect);
    for (const entry of sheet.entries) {
      if (entry.sourceType !== "board" || !entry.sourceRect) continue;
      const ec = rectCenter(entry.sourceRect);
      if (
        rectIoU(worldRect, entry.sourceRect) > 0.35 ||
        pointInRect(nc.x, nc.y, entry.sourceRect) ||
        pointInRect(ec.x, ec.y, worldRect)
      ) {
        return entry;
      }
    }
    return null;
  }

  function pruneOrphanedEntries(sheet) {
    if (!sheet || sheet.type !== "board" || !sheet.entries.length) return;
    const aliveIds = new Set(sheet.elements.map((el) => el.id));
    const liveAnswerEntryIds = new Set(
      sheet.elements.filter((el) => el.type === "answer" && el.entryId).map((el) => el.entryId)
    );
    const kept = [];
    let removedSelected = false;
    for (const entry of sheet.entries) {
      if (entry.sourceType !== "board" || !entry.sourceRect) {
        kept.push(entry);
        continue;
      }
      // Keep solved entries as long as their native canvas answer element exists
      if (entry.status === "ok" && liveAnswerEntryIds.has(entry.id)) {
        kept.push(entry);
        continue;
      }
      const surviving = (entry.sourceIds || []).filter((id) => aliveIds.has(id));
      const now = findIntersectingElementIds(sheet, entry.sourceRect);
      // Keep solved entries alive if their answer element exists OR was erased (so Ctrl+Z restores full steps)
      if (entry.status === "ok") {
        entry.sourceIds = now.length > 0 ? now : surviving;
        kept.push(entry);
      } else if (surviving.length === 0 && now.length === 0) {
        if (sheet.selectedEntryId === entry.id) removedSelected = true;
      } else {
        entry.sourceIds = now.length > 0 ? now : surviving;
        kept.push(entry);
      }
    }
    sheet.entries = kept;
    if (removedSelected) {
      sheet.selectedEntryId = kept[0]?.id || null;
    }
    rebuildInlineAnswerTags();
  }

  function startBoardPointerDown(e, forcedAnswerEl = null) {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board" || e.button === 2) return;
    if (!forcedAnswerEl && e.target !== canvasEl) return;
    closeAllPopovers();
    const rect = canvasEl.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const wp = screenToWorld(sheet, sx, sy);

    try { canvasEl.setPointerCapture(e.pointerId); } catch (_err) {}
    boardStage.classList.add("is-interacting");
    interaction.pointerId = e.pointerId;
    interaction.startScreen = { x: sx, y: sy };
    interaction.startWorld = wp;

    if (e.button === 1 || state.spacePanActive || state.tool === "pan") {
      interaction.mode = "pan";
      interaction.startPan = { x: sheet.panX, y: sheet.panY };
      updateBoardCursor("panning");
      return;
    }

    if (state.tool === "pen") {
      interaction.mode = "draw";
      interaction.activeStroke = {
        id: uid("st"),
        type: "stroke",
        size: state.penWeight / sheet.zoom,
        color: state.inkChoice,
        points: [wp],
      };
      scheduleBoardRender();
      return;
    }

    if (state.tool === "shape") {
      interaction.mode = "shape";
      interaction.activeShape = {
        id: uid("shp"),
        type: "shape",
        shape: state.shapeType,
        x1: wp.x,
        y1: wp.y,
        x2: wp.x,
        y2: wp.y,
        size: state.penWeight / sheet.zoom,
        color: state.inkChoice,
      };
      scheduleBoardRender();
      return;
    }

    if (state.tool === "eraser") {
      interaction.mode = "erase";
      interaction.eraseMutated = false;
      interaction.eraseSnapshot = deepClone(sheet.elements);
      applyBoardEraser(sheet, wp);
      return;
    }

    if (state.tool === "solve") {
      interaction.mode = "solve";
      interaction.dragRect = { x: wp.x, y: wp.y, w: 0, h: 0 };
      scheduleBoardRender();
      return;
    }

    if (state.tool === "select") {
      const hit = !forcedAnswerEl ? hitTestSelectionHandle(sheet, wp) : null;
      if (hit && hit.handle === "move") {
        interaction.mode = "move";
        interaction.moveStartElements = deepClone(sheet.elements.filter((el) => sheet.selectedIds.has(el.id)));
        updateBoardCursor("move");
        return;
      }
      if (hit && hit.handle !== "move") {
        interaction.mode = "resize";
        interaction.resizeHandle = hit.handle;
        interaction.resizeStartBounds = hit.bounds;
        interaction.moveStartElements = deepClone(sheet.elements.filter((el) => sheet.selectedIds.has(el.id)));
        updateBoardCursor(hit.handle === "nw" || hit.handle === "se" ? "nwse" : "nesw");
        return;
      }
      const clicked = forcedAnswerEl || hitTestElement(sheet, wp);
      if (clicked) {
        if (!e.shiftKey) sheet.selectedIds.clear();
        sheet.selectedIds.add(clicked.id);
        if (clicked.type === "answer" && clicked.entryId) {
          sheet.selectedEntryId = clicked.entryId;
          renderInspector();
        }
        interaction.mode = "move";
        interaction.moveStartElements = deepClone(sheet.elements.filter((el) => sheet.selectedIds.has(el.id)));
        scheduleBoardRender();
        return;
      }
      sheet.selectedIds.clear();
      interaction.mode = "marquee";
      interaction.dragRect = { x: wp.x, y: wp.y, w: 0, h: 0 };
      scheduleBoardRender();
    }
  }

  boardStage.addEventListener("pointerdown", (e) => startBoardPointerDown(e, null));

  function applyBoardEraser(sheet, wp) {
    const r = state.eraserRadiusPx / sheet.zoom;
    const next = [];
    let changed = false;
    for (const el of sheet.elements) {
      if (el.type === "stroke") {
        const res = eraseStrokeAt(el, wp.x, wp.y, r);
        if (res.changed) changed = true;
        next.push(...res.pieces);
      } else if (el.type === "shape") {
        if (shapeDistanceAt(el, wp.x, wp.y) <= r + (el.size || 3) * 0.5) {
          changed = true;
        } else {
          next.push(el);
        }
      } else if (el.type === "answer") {
        if (pointInRect(wp.x, wp.y, getElementBounds(el), r * 0.6)) {
          changed = true;
        } else {
          next.push(el);
        }
      } else {
        next.push(el);
      }
    }
    if (changed) {
      interaction.eraseMutated = true;
      sheet.elements = next;
      pruneOrphanedEntries(sheet);
      renderInspector();
      scheduleBoardRender();
    }
  }

  boardStage.addEventListener("pointermove", (e) => {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board") return;
    const rect = canvasEl.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const wp = screenToWorld(sheet, sx, sy);

    if (state.tool === "eraser" && !state.spacePanActive) {
      const d = state.eraserRadiusPx * 2;
      eraserCursorEl.style.width = `${d}px`;
      eraserCursorEl.style.height = `${d}px`;
      eraserCursorEl.style.left = `${e.clientX}px`;
      eraserCursorEl.style.top = `${e.clientY}px`;
      eraserCursorEl.hidden = false;
    } else {
      eraserCursorEl.hidden = true;
    }

    if (!interaction.mode) {
      if (state.tool === "select" && !state.spacePanActive) {
        const hit = hitTestSelectionHandle(sheet, wp);
        if (hit?.handle === "move") updateBoardCursor("move");
        else if (hit?.handle === "nw" || hit?.handle === "se") updateBoardCursor("nwse");
        else if (hit?.handle === "ne" || hit?.handle === "sw") updateBoardCursor("nesw");
        else updateBoardCursor();
      }
      return;
    }

    if (interaction.mode === "pan") {
      sheet.panX = interaction.startPan.x + (sx - interaction.startScreen.x);
      sheet.panY = interaction.startPan.y + (sy - interaction.startScreen.y);
      scheduleBoardRender();
      return;
    }

    if (interaction.mode === "draw" && interaction.activeStroke) {
      const last = interaction.activeStroke.points[interaction.activeStroke.points.length - 1];
      if (!last || Math.hypot(wp.x - last.x, wp.y - last.y) >= 1.2 / sheet.zoom) {
        interaction.activeStroke.points.push(wp);
        scheduleBoardRender();
      }
      return;
    }

    if (interaction.mode === "shape" && interaction.activeShape) {
      const c = constrainShapeCoords(
        interaction.activeShape.shape,
        interaction.startWorld.x,
        interaction.startWorld.y,
        wp.x,
        wp.y,
        e.shiftKey
      );
      interaction.activeShape.x1 = c.x1;
      interaction.activeShape.y1 = c.y1;
      interaction.activeShape.x2 = c.x2;
      interaction.activeShape.y2 = c.y2;
      scheduleBoardRender();
      return;
    }

    if (interaction.mode === "erase") { applyBoardEraser(sheet, wp); return; }

    if (interaction.mode === "marquee" || interaction.mode === "solve") {
      interaction.dragRect = normalizeRect(interaction.startWorld, wp);
      scheduleBoardRender();
      return;
    }

    if (interaction.mode === "move" && interaction.moveStartElements) {
      const dx = wp.x - interaction.startWorld.x;
      const dy = wp.y - interaction.startWorld.y;
      const map = new Map(interaction.moveStartElements.map((m) => [m.id, m]));
      for (const el of sheet.elements) {
        const orig = map.get(el.id);
        if (!orig) continue;
        if (el.type === "stroke") el.points = orig.points.map((p) => ({ x: p.x + dx, y: p.y + dy }));
        else if (el.type === "shape") {
          el.x1 = orig.x1 + dx; el.y1 = orig.y1 + dy;
          el.x2 = orig.x2 + dx; el.y2 = orig.y2 + dy;
        } else if (el.type === "image" || el.type === "answer") {
          el.x = orig.x + dx; el.y = orig.y + dy;
          if (el.type === "answer") el.userMoved = true;
        }
      }
      scheduleBoardRender();
      return;
    }

    if (interaction.mode === "resize" && interaction.resizeStartBounds && interaction.moveStartElements) {
      const ob = interaction.resizeStartBounds;
      const h = interaction.resizeHandle;
      const ax = h.includes("w") ? ob.x + ob.w : ob.x;
      const ay = h.includes("n") ? ob.y + ob.h : ob.y;
      const nw = Math.max(18 / sheet.zoom, Math.abs(wp.x - ax));
      const nh = Math.max(18 / sheet.zoom, Math.abs(wp.y - ay));
      const scale = Math.max(0.25, ((ob.w > 0 ? nw / ob.w : 1) + (ob.h > 0 ? nh / ob.h : 1)) * 0.5);
      const map = new Map(interaction.moveStartElements.map((m) => [m.id, m]));
      for (const el of sheet.elements) {
        const orig = map.get(el.id);
        if (!orig) continue;
        if (el.type === "stroke") {
          el.points = orig.points.map((p) => ({ x: ax + (p.x - ax) * scale, y: ay + (p.y - ay) * scale }));
          el.size = Math.max(1, (orig.size || 3) * scale);
        } else if (el.type === "shape") {
          el.x1 = ax + (orig.x1 - ax) * scale; el.y1 = ay + (orig.y1 - ay) * scale;
          el.x2 = ax + (orig.x2 - ax) * scale; el.y2 = ay + (orig.y2 - ay) * scale;
          el.size = Math.max(1, (orig.size || 3) * scale);
        } else if (el.type === "image") {
          el.x = ax + (orig.x - ax) * scale;
          el.y = ay + (orig.y - ay) * scale;
          el.width = orig.width * scale;
          el.height = orig.height * scale;
        } else if (el.type === "answer") {
          el.x = ax + (orig.x - ax) * scale;
          el.y = ay + (orig.y - ay) * scale;
          el.fontSize = Math.max(16, Math.min(96, (orig.fontSize || 24) * scale));
          el.width = (orig.width || 80) * scale;
          el.height = (orig.height || 36) * scale;
          el.userMoved = true;
        }
      }
      syncAnswerOverlaySizes(sheet);
      scheduleBoardRender();
    }
  });

  function finishPointer(e) {
    const sheet = getActiveSheet();
    if (!interaction.mode || !sheet) return;
    if (e && interaction.pointerId != null) {
      try { canvasEl.releasePointerCapture(interaction.pointerId); } catch (_err) {}
    }
    boardStage.classList.remove("is-interacting");
    const mode = interaction.mode;
    const dr = interaction.dragRect;

    if (mode === "draw" && interaction.activeStroke) {
      pushBoardUndo(sheet);
      sheet.elements.push(interaction.activeStroke);
      interaction.activeStroke = null;
    } else if (mode === "shape" && interaction.activeShape) {
      const sh = interaction.activeShape;
      if (Math.hypot(sh.x2 - sh.x1, sh.y2 - sh.y1) >= 6 / sheet.zoom) {
        pushBoardUndo(sheet);
        sheet.elements.push(sh);
      }
      interaction.activeShape = null;
    } else if (mode === "erase" && interaction.eraseMutated && interaction.eraseSnapshot) {
      sheet.undoStack.push(interaction.eraseSnapshot);
      if (sheet.undoStack.length > 60) sheet.undoStack.shift();
      sheet.redoStack = [];
      updateHistoryButtons();
    } else if (mode === "marquee" && dr) {
      for (const el of sheet.elements) {
        if (rectsIntersect(getElementBounds(el), dr)) sheet.selectedIds.add(el.id);
      }
    } else if ((mode === "move" || mode === "resize") && interaction.moveStartElements) {
      const curr = deepClone(sheet.elements);
      const map = new Map(interaction.moveStartElements.map((m) => [m.id, m]));
      const changed = JSON.stringify(sheet.elements.filter((el) => sheet.selectedIds.has(el.id))) !== JSON.stringify(interaction.moveStartElements);
      if (changed) {
        sheet.undoStack.push(deepClone(sheet.elements.map((el) => map.get(el.id) || el)));
        if (sheet.undoStack.length > 60) sheet.undoStack.shift();
        sheet.redoStack = [];
        sheet.elements = curr;
        updateHistoryButtons();
      }
    } else if (mode === "solve" && dr && dr.w >= 14 / sheet.zoom && dr.h >= 12 / sheet.zoom) {
      solveBoardRegion(sheet, dr);
    }

    interaction.mode = null;
    interaction.pointerId = null;
    interaction.activeShape = null;
    interaction.dragRect = null;
    interaction.moveStartElements = null;
    interaction.eraseSnapshot = null;
    interaction.eraseMutated = false;
    updateBoardCursor();
    scheduleBoardRender();
  }

  boardStage.addEventListener("pointerup", finishPointer);
  boardStage.addEventListener("pointercancel", finishPointer);
  boardStage.addEventListener("pointerleave", () => { eraserCursorEl.hidden = true; });

  // Scroll-wheel zoom strictly clamped between 50% and 250%
  boardStage.addEventListener("wheel", (e) => {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board") return;
    e.preventDefault();
    const rect = canvasEl.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.1 : 1 / 1.1;
    const nextZoom = Math.max(0.5, Math.min(2.5, sheet.zoom * factor));
    const wx = (sx - sheet.panX) / sheet.zoom;
    const wy = (sy - sheet.panY) / sheet.zoom;
    sheet.zoom = nextZoom;
    sheet.panX = sx - wx * nextZoom;
    sheet.panY = sy - wy * nextZoom;
    scheduleBoardRender();
  }, { passive: false });

  function duplicateSelection() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board" || !sheet.selectedIds.size) return;
    pushBoardUndo(sheet);
    const off = 28 / sheet.zoom;
    const nextSel = new Set();
    for (const el of [...sheet.elements]) {
      if (!sheet.selectedIds.has(el.id)) continue;
      const copy = deepClone(el);
      copy.id = uid(el.type === "image" ? "img" : el.type === "shape" ? "shp" : el.type === "answer" ? "ans" : "st");
      if (copy.type === "stroke") copy.points = copy.points.map((p) => ({ x: p.x + off, y: p.y + off }));
      else if (copy.type === "shape") { copy.x1 += off; copy.y1 += off; copy.x2 += off; copy.y2 += off; }
      else { copy.x += off; copy.y += off; }
      sheet.elements.push(copy);
      nextSel.add(copy.id);
    }
    sheet.selectedIds = nextSel;
    rebuildInlineAnswerTags();
    scheduleBoardRender();
  }

  function deleteSelection() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board" || !sheet.selectedIds.size) return;
    pushBoardUndo(sheet);
    sheet.elements = sheet.elements.filter((el) => !sheet.selectedIds.has(el.id));
    sheet.selectedIds.clear();
    pruneOrphanedEntries(sheet);
    renderInspector();
    scheduleBoardRender();
  }

  // Render clean black-on-white PNG crop for OCR (skips solved answer elements)
  function renderBoardRegionToPng(sheet, worldRect, maxDim = 1400) {
    const pad = 16 / Math.max(0.5, sheet.zoom);
    const rx = worldRect.x - pad, ry = worldRect.y - pad;
    const rw = Math.max(10, worldRect.w + pad * 2), rh = Math.max(10, worldRect.h + pad * 2);
    let scale = 2.2;
    if (rw * scale > maxDim || rh * scale > maxDim) scale = maxDim / Math.max(rw, rh);
    scale = Math.max(1.0, scale);

    const out = document.createElement("canvas");
    out.width = Math.max(32, Math.round(rw * scale));
    out.height = Math.max(32, Math.round(rh * scale));
    const octx = out.getContext("2d");
    octx.fillStyle = "#ffffff";
    octx.fillRect(0, 0, out.width, out.height);
    octx.save();
    octx.scale(scale, scale);
    octx.translate(-rx, -ry);
    let hasInk = false;
    for (const el of sheet.elements) {
      if (el.type === "answer") continue;
      if (!rectsIntersect(getElementBounds(el), worldRect)) continue;
      hasInk = true;
      if (el.type === "stroke") drawSmoothStroke(octx, el, "#000000");
      else if (el.type === "shape") drawShape(octx, el, "#000000");
      else if (el.type === "image") {
        const img = getLoadedImage(el.dataUrl);
        if (img) octx.drawImage(img, el.x, el.y, el.width, el.height);
      }
    }
    octx.restore();
    return hasInk ? out.toDataURL("image/png") : null;
  }

  // Persistent native canvas answers (scaled with zoom, movable, erasable, undoable)
  const tagDomMap = new Map();

  function upsertAnswerElementForEntry(sheet, entry) {
    if (!sheet || sheet.type !== "board" || !entry || entry.status !== "ok" || !entry.sourceRect) return null;
    const sr = entry.sourceRect;
    const rawAns = entry.exactLatex || entry.approx || "";
    const dispLatex = needsEqualsPrefix(rawAns) ? `= ${rawAns}` : rawAns;
    const plainText = needsEqualsPrefix(rawAns) ? `= ${latexToPlainApprox(rawAns)}` : latexToPlainApprox(rawAns);
    const fontSize = Math.round(Math.max(24, Math.min(54, sr.h * 0.62)));
    const compact = rawAns.length <= 22 && !/\\text\{\s*or\s*\}|\\begin\{/i.test(rawAns);

    let existing = sheet.elements.find((el) => el.type === "answer" && el.entryId === entry.id);
    if (existing) {
      existing.latex = dispLatex;
      existing.plainText = plainText;
      if (!existing.userMoved) {
        existing.fontSize = fontSize;
        existing.x = compact ? sr.x + sr.w + 20 : sr.x;
        existing.y = compact ? sr.y + sr.h * 0.5 - fontSize * 0.72 : sr.y + sr.h + 14;
      }
      return existing;
    }

    pushBoardUndo(sheet);
    const ansEl = {
      id: uid("ans"),
      type: "answer",
      entryId: entry.id,
      x: compact ? sr.x + sr.w + 20 : sr.x,
      y: compact ? sr.y + sr.h * 0.5 - fontSize * 0.72 : sr.y + sr.h + 14,
      width: Math.max(60, plainText.length * fontSize * 0.58),
      height: Math.round(fontSize * 1.45),
      fontSize,
      latex: dispLatex,
      plainText,
      renderStyle: "ink",
      userMoved: false,
      color: "answer",
    };
    sheet.elements.push(ansEl);
    return ansEl;
  }

  function renderAnswerElementContent(ansEl, domEl) {
    const content = domEl.querySelector(".answer-content");
    if (!content) return;
    domEl.style.fontSize = `${ansEl.fontSize || 26}px`;
    domEl.classList.add("style-ink");
    // Render true 2D math layout via KaTeX (stacked fractions, radicals, exponents, matrices)
    // styled with the handwritten font override in CSS.
    renderLatexInto(content, ansEl.latex || ansEl.plainText || "", true);
  }

  function syncAnswerOverlaySizes(sheet) {
    if (!sheet || sheet.type !== "board") return;
    for (const el of sheet.elements) {
      if (el.type !== "answer") continue;
      const domEl = tagDomMap.get(el.id);
      if (!domEl) continue;
      domEl.style.fontSize = `${el.fontSize || 24}px`;
      if (domEl.offsetWidth > 0) el.width = domEl.offsetWidth;
      if (domEl.offsetHeight > 0) el.height = domEl.offsetHeight;
    }
  }

  function rebuildInlineAnswerTags() {
    inlineTagsLayer.innerHTML = "";
    tagDomMap.clear();
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board") return;

    // 1. Mount persistent native canvas answer elements
    for (const ansEl of sheet.elements) {
      if (ansEl.type !== "answer") continue;
      const domEl = document.createElement("div");
      domEl.className = `answer-overlay${sheet.selectedIds.has(ansEl.id) ? " selected" : ""}`;
      domEl.setAttribute("role", "button");
      domEl.tabIndex = 0;
      domEl.title = "Click to inspect steps · Move with Select (S) or erase with Eraser (E)";

      const content = document.createElement("span");
      content.className = "answer-content";
      domEl.appendChild(content);

      const bar = document.createElement("div");
      bar.className = "answer-hover-bar";
      bar.innerHTML = `
        <button type="button" class="answer-mini-btn danger" data-ans-action="delete" title="Delete Answer">×</button>
      `;
      bar.addEventListener("pointerdown", (e) => e.stopPropagation());
      bar.addEventListener("click", (e) => {
        e.stopPropagation();
        const act = e.target.closest("[data-ans-action]")?.dataset.ansAction;
        if (act === "delete") {
          pushBoardUndo(sheet);
          sheet.elements = sheet.elements.filter((item) => item.id !== ansEl.id);
          sheet.selectedIds.delete(ansEl.id);
          pruneOrphanedEntries(sheet);
          renderInspector();
          scheduleBoardRender();
        }
      });
      domEl.appendChild(bar);

      domEl.addEventListener("pointerdown", (e) => {
        if (e.target.closest(".answer-hover-bar")) return;
        if (state.tool === "select" || state.tool === "pan" || state.spacePanActive) {
          e.stopPropagation();
          startBoardPointerDown(e, ansEl);
        } else if (state.tool === "pen") {
          e.stopPropagation();
        }
      });
      domEl.addEventListener("click", (e) => {
        if (e.target.closest(".answer-hover-bar")) return;
        if (state.tool === "eraser" || state.tool === "shape" || state.tool === "solve") return;
        e.stopPropagation();
        if (ansEl.entryId) selectEntry(ansEl.entryId, true);
      });

      inlineTagsLayer.appendChild(domEl);
      tagDomMap.set(ansEl.id, domEl);
      renderAnswerElementContent(ansEl, domEl);
    }

    // 2. Mount temporary status chips for loading or error entries (not yet committed)
    for (const entry of sheet.entries) {
      if (entry.sourceType !== "board" || !entry.sourceRect || entry.status === "ok") continue;
      const chip = document.createElement("div");
      chip.className = `inline-answer-tag ${entry.status === "loading" ? "is-loading" : "is-error"}`;
      if (entry.status === "loading") {
        chip.innerHTML = `<span class="tag-spinner"></span><span>${escapeHtml(entry.loadingText || "Thinking…")}</span>`;
      } else {
        chip.textContent = entry.status === "model_not_installed" ? "Install OCR model" : (entry.error || "Error");
        chip.addEventListener("click", (e) => {
          e.stopPropagation();
          if (entry.status === "model_not_installed") openModelModal();
          else selectEntry(entry.id, true);
        });
      }
      inlineTagsLayer.appendChild(chip);
      tagDomMap.set(`status_${entry.id}`, chip);
    }

    requestAnimationFrame(() => {
      syncAnswerOverlaySizes(sheet);
      positionInlineAnswerTags();
    });
  }

  function needsEqualsPrefix(latex) {
    const s = String(latex || "").trim();
    if (!s || s.startsWith("=")) return false;
    if (/\\text\{\s*or\s*\}/i.test(s)) return false;
    if (/^(?:\\[a-zA-Z]+|[a-zA-Z])(?:_[a-zA-Z0-9{}]+)?\s*=/.test(s)) return false;
    return true;
  }

  function formatStepBodyForNarrowPane(body) {
    const src = String(body || "");
    const token = "\\boxed{";
    let out = "";
    let i = 0;
    while (i < src.length) {
      const idx = src.indexOf(token, i);
      if (idx === -1) {
        out += src.slice(i);
        break;
      }
      out += src.slice(i, idx);
      let depth = 1;
      let j = idx + token.length;
      while (j < src.length && depth > 0) {
        if (src[j] === "{") depth += 1;
        else if (src[j] === "}") depth -= 1;
        j += 1;
      }
      const inner = src.slice(idx + token.length, j - 1);
      const parts = inner.split(/\s*(?:\\quad\s*|\\qquad\s*|;\s*)?\\text\{\s*or\s*\}(?:\s*\\quad|\s*\\qquad)?\s*/i)
        .map((p) => p.trim())
        .filter(Boolean);
      if (depth === 0 && parts.length > 1) {
        out += `\\boxed{\\begin{gathered}${parts.join(" \\\\ \\text{\\scriptsize or} \\\\ ")}\\end{gathered}}`;
      } else {
        out += src.slice(idx, j);
      }
      i = j;
    }
    return out;
  }

  function formatApproxText(approx) {
    const s = String(approx || "").trim();
    if (!s) return "";
    let out = (s.includes("≈") || /^(exact\b|matrix\b|\d+\s*[×x]\s*\d+|no\s+real|symbolic)/i.test(s))
      ? s
      : `≈ ${s}`;
    // Keep comma-separated complex/multi roots intact on separate lines
    if (out.includes(",") && out.length > 34) {
      out = out.replace(/,\s+(?=[+-]?\d)/g, ",\n");
    }
    return out;
  }

  function splitAnswerLines(latex) {
    const s = String(latex || "").trim();
    if (!s) return [];
    const parts = s.split(/\s*(?:\\quad\s*|\\qquad\s*|;\s*)?\\text\{\s*or\s*\}(?:\s*\\quad|\s*\\qquad)?\s*/i)
      .map((p) => p.trim())
      .filter(Boolean);
    return parts.length > 1 ? parts : [s];
  }

  function formatStepBodyHtml(text) {
    // Strip legacy internal AST debug markers like "*(State: ...)*"
    const cleaned = String(text || "").replace(/\s*\*\(State:\s*\$[^$]*\$\)\*/gi, "").trim();
    // Split on display/inline math delimiters so *, _, ` inside math are untouched
    const parts = cleaned.split(/(\$\$[\s\S]*?\$\$|\$[^$\n]+?\$)/g);
    return parts.map((chunk, idx) => {
      if (idx % 2 === 1) return escapeHtml(chunk);
      return escapeHtml(chunk)
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/(^|[\s(])\*([^*\n]+?)\*(?=[\s).,;:]|$)/g, "$1<em>$2</em>")
        .replace(/\n/g, "<br>");
    }).join("");
  }

  function groupDerivationSteps(rawSteps) {
    const groups = [];
    for (const raw of rawSteps || []) {
      const line = String(raw || "").trim();
      if (!line) continue;
      const m = line.match(/^\*\*([^*]+)\*\*:?\s*(.*)$/s);
      if (m) {
        const title = m[1].trim().replace(/:$/, "");
        const body = m[2].trim();
        groups.push({ title, bodyLines: body ? [body] : [] });
      } else if (groups.length > 0) {
        groups[groups.length - 1].bodyLines.push(line);
      } else {
        groups.push({ title: "Derivation", bodyLines: [line] });
      }
    }
    return groups;
  }

  function positionInlineAnswerTags() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board") return;

    // Position persistent native answer elements strictly in world coordinates (pans & zooms identically with strokes)
    for (const ansEl of sheet.elements) {
      if (ansEl.type !== "answer") continue;
      const domEl = tagDomMap.get(ansEl.id);
      if (!domEl) continue;
      domEl.classList.toggle("selected", sheet.selectedIds.has(ansEl.id));
      const sx = ansEl.x * sheet.zoom + sheet.panX;
      const sy = ansEl.y * sheet.zoom + sheet.panY;
      domEl.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px) scale(${sheet.zoom.toFixed(4)})`;
    }

    // Position temporary loading/error chips near the equation
    for (const entry of sheet.entries) {
      if (entry.sourceType !== "board" || !entry.sourceRect || entry.status === "ok") continue;
      const chip = tagDomMap.get(`status_${entry.id}`);
      if (!chip) continue;
      const sr = entry.sourceRect;
      const pos = worldToScreen(sheet, sr.x + sr.w * 0.5, sr.y + sr.h);
      const cw = chip.offsetWidth || 100;
      chip.style.transform = `translate(${Math.round(pos.x - cw * 0.5)}px, ${Math.round(pos.y + 10)}px)`;
    }
  }

  async function solveBoardRegion(sheet, worldRect) {
    const sourceIds = findIntersectingElementIds(sheet, worldRect);
    const dataUrl = renderBoardRegionToPng(sheet, worldRect);
    if (!dataUrl || sourceIds.length === 0) {
      showToast("No strokes found inside the selected region.");
      return;
    }

    // Deduplicate overlapping solves (IoU > 0.35 or center inside existing rect)
    const initialLabel = getOcrLoadingLabel();
    let entry = findOverlappingEntry(sheet, worldRect);
    if (entry) {
      entry.sourceRect = { ...worldRect };
      entry.sourceIds = sourceIds;
      entry.status = "loading";
      entry.loadingText = initialLabel;
      entry.timestamp = Date.now();
    } else {
      entry = {
        id: uid("eq"),
        sourceType: "board",
        sourceRect: { ...worldRect },
        sourceIds,
        status: "loading",
        loadingText: initialLabel,
        operation: "EVALUATION",
        latex: "",
        exactLatex: "",
        approx: "",
        steps: [],
        engineLabel: "",
        ocrMs: 0,
        solveMs: 0,
        totalMs: 0,
        error: "",
        timestamp: Date.now(),
      };
      sheet.entries.unshift(entry);
    }

    sheet.selectedEntryId = entry.id;
    rebuildInlineAnswerTags();
    renderInspector();
    scheduleBoardRender();

    await runOcrAndSolveForEntry(sheet, entry, dataUrl);
  }

  // ===================================================================
  // ZONE C2: STRUCTURED SCRATCHPAD
  // ===================================================================
  function createScratchpadCard() {
    return {
      id: uid("card"),
      strokes: [],
      undoStack: [],
      redoStack: [],
      entryId: null,
      canvas: null,
      hintEl: null,
      undoBtn: null,
      redoBtn: null,
      stripEl: null,
    };
  }

  function renderScratchpadCards() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "scratchpad") return;
    scratchpadCardsEl.innerHTML = "";
    for (const card of sheet.cards) {
      mountScratchpadCard(sheet, card);
    }
    requestAnimationFrame(() => redrawActiveScratchpad());
  }

  function mountScratchpadCard(sheet, card) {
    const el = document.createElement("article");
    el.className = `sp-card${card.entryId && card.entryId === sheet.selectedEntryId ? " selected" : ""}`;

    const wrap = document.createElement("div");
    wrap.className = "sp-card-wrap";
    wrap.setAttribute("data-paper", state.paperStyle);

    const canvas = document.createElement("canvas");
    canvas.className = `sp-canvas${state.tool === "eraser" ? " is-eraser" : ""}`;
    wrap.appendChild(canvas);

    const hint = document.createElement("div");
    hint.className = `sp-hint${card.strokes.length ? " hidden" : ""}`;
    hint.textContent = "Write an equation here";
    wrap.appendChild(hint);

    const tl = document.createElement("div");
    tl.className = "sp-controls-tl";

    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "sp-btn play";
    playBtn.title = "Solve Equation";
    playBtn.innerHTML = `<svg viewBox="0 0 24 24" width="13" height="13" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>`;
    playBtn.addEventListener("click", () => solveScratchpadCard(sheet, card));
    tl.appendChild(playBtn);

    const cUndo = document.createElement("button");
    cUndo.type = "button";
    cUndo.className = "sp-btn";
    cUndo.title = "Undo";
    cUndo.disabled = card.undoStack.length === 0;
    cUndo.innerHTML = `<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/></svg>`;
    cUndo.addEventListener("click", () => {
      if (!card.undoStack.length) return;
      card.redoStack.push(deepClone(card.strokes));
      card.strokes = card.undoStack.pop();
      redrawCard(card);
    });
    tl.appendChild(cUndo);

    const cRedo = document.createElement("button");
    cRedo.type = "button";
    cRedo.className = "sp-btn";
    cRedo.title = "Redo";
    cRedo.disabled = card.redoStack.length === 0;
    cRedo.innerHTML = `<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 7v6h-6"/><path d="M3 17a9 9 0 0 1 9-9 9 9 0 0 1 6 2.3l3 2.7"/></svg>`;
    cRedo.addEventListener("click", () => {
      if (!card.redoStack.length) return;
      card.undoStack.push(deepClone(card.strokes));
      card.strokes = card.redoStack.pop();
      redrawCard(card);
    });
    tl.appendChild(cRedo);
    wrap.appendChild(tl);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "sp-btn delete";
    delBtn.title = "Delete Equation";
    delBtn.innerHTML = `<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>`;
    delBtn.addEventListener("click", () => {
      if (card.entryId) {
        sheet.entries = sheet.entries.filter((e) => e.id !== card.entryId);
        if (sheet.selectedEntryId === card.entryId) sheet.selectedEntryId = sheet.entries[0]?.id || null;
      }
      sheet.cards = sheet.cards.filter((c) => c.id !== card.id);
      if (sheet.cards.length === 0) sheet.cards.push(createScratchpadCard());
      renderScratchpadCards();
      renderInspector();
    });
    wrap.appendChild(delBtn);

    const strip = document.createElement("div");
    strip.className = "sp-answer-strip";
    strip.hidden = true;
    strip.addEventListener("click", () => {
      if (card.entryId) selectEntry(card.entryId, true);
    });

    el.appendChild(wrap);
    el.appendChild(strip);
    scratchpadCardsEl.appendChild(el);

    card.canvas = canvas;
    card.hintEl = hint;
    card.undoBtn = cUndo;
    card.redoBtn = cRedo;
    card.stripEl = strip;
    card.el = el;

    bindCardDrawing(card, canvas);
    updateCardStrip(sheet, card);
  }

  function bindCardDrawing(card, canvas) {
    let drawing = false;
    let active = null;
    let snap = null;
    let mutated = false;
    const pos = (e) => {
      const r = canvas.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    canvas.addEventListener("pointerdown", (e) => {
      try { canvas.setPointerCapture(e.pointerId); } catch (_err) {}
      drawing = true;
      const p = pos(e);
      if (state.tool === "eraser") {
        snap = deepClone(card.strokes);
        mutated = false;
        const next = [];
        for (const s of card.strokes) {
          const res = eraseStrokeAt(s, p.x, p.y, 16);
          if (res.changed) mutated = true;
          next.push(...res.pieces);
        }
        if (mutated) { card.strokes = next; redrawCard(card); }
      } else {
        card.undoStack.push(deepClone(card.strokes));
        if (card.undoStack.length > 40) card.undoStack.shift();
        card.redoStack = [];
        active = { id: uid("cst"), type: "stroke", size: state.penWeight, color: state.inkChoice, points: [p] };
        card.strokes.push(active);
        redrawCard(card);
      }
      e.preventDefault();
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drawing) return;
      const p = pos(e);
      if (state.tool === "eraser") {
        const next = [];
        let changed = false;
        for (const s of card.strokes) {
          const res = eraseStrokeAt(s, p.x, p.y, 16);
          if (res.changed) changed = true;
          next.push(...res.pieces);
        }
        if (changed) { mutated = true; card.strokes = next; redrawCard(card); }
      } else if (active) {
        const last = active.points[active.points.length - 1];
        if (!last || Math.hypot(p.x - last.x, p.y - last.y) >= 1.2) {
          active.points.push(p);
          redrawCard(card);
        }
      }
      e.preventDefault();
    });
    const end = (e) => {
      if (!drawing) return;
      drawing = false;
      try { canvas.releasePointerCapture(e.pointerId); } catch (_err) {}
      if (state.tool === "eraser" && mutated && snap) {
        card.undoStack.push(snap);
        card.redoStack = [];
      }
      active = null; snap = null; mutated = false;
      redrawCard(card);
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
  }

  function redrawCard(card) {
    if (!card?.canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const cctx = card.canvas.getContext("2d");
    const w = card.canvas.width / dpr, h = card.canvas.height / dpr;
    cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cctx.clearRect(0, 0, w, h);
    for (const s of card.strokes) drawSmoothStroke(cctx, s, resolveStrokeColor(s.color));
    if (card.undoBtn) card.undoBtn.disabled = card.undoStack.length === 0;
    if (card.redoBtn) card.redoBtn.disabled = card.redoStack.length === 0;
    if (card.hintEl) card.hintEl.classList.toggle("hidden", card.strokes.length > 0);
  }

  function redrawActiveScratchpad() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "scratchpad") return;
    const dpr = window.devicePixelRatio || 1;
    for (const card of sheet.cards) {
      if (!card.canvas) continue;
      card.canvas.classList.toggle("is-eraser", state.tool === "eraser");
      const r = card.canvas.parentElement.getBoundingClientRect();
      card.canvas.width = Math.max(1, Math.floor(r.width)) * dpr;
      card.canvas.height = Math.max(1, Math.floor(r.height)) * dpr;
      redrawCard(card);
    }
  }

  function updateCardStrip(sheet, card) {
    if (!card.stripEl) return;
    const entry = sheet.entries.find((e) => e.id === card.entryId);
    if (!entry) { card.stripEl.hidden = true; return; }
    card.stripEl.hidden = false;
    card.el?.classList.toggle("selected", sheet.selectedEntryId === entry.id);
    card.stripEl.innerHTML = "";

    if (entry.status === "loading") {
      card.stripEl.innerHTML = `<div class="sp-answer-math"><span class="tag-spinner"></span><span style="font-size:12px;color:var(--accent-brand)">${escapeHtml(entry.loadingText || "Solving…")}</span></div>`;
      return;
    }
    if (entry.status !== "ok") {
      card.stripEl.innerHTML = `<span style="font-size:12px;color:var(--danger)">${escapeHtml(entry.error || "Error")}</span>`;
      return;
    }
    const math = document.createElement("div");
    math.className = "sp-answer-math";
    const expr = document.createElement("span");
    expr.className = "sp-answer-expr";
    const exprLatex = cleanDisplayLatex(entry.latex);
    renderLatexInto(expr, exprLatex, false);
    const ansLatex = entry.exactLatex || entry.approx || "";
    const sep = document.createElement("span");
    sep.className = "sp-answer-sep";
    sep.textContent = (exprLatex.includes("=") || !needsEqualsPrefix(ansLatex)) ? "→" : "=";
    const val = document.createElement("span");
    val.className = "sp-answer-val";
    renderLatexInto(val, ansLatex, false);
    math.appendChild(expr);
    math.appendChild(sep);
    math.appendChild(val);
    card.stripEl.appendChild(math);
  }

  async function solveScratchpadCard(sheet, card) {
    if (!card.strokes.length) {
      const existing = sheet.entries.find((e) => e.id === card.entryId);
      if (existing?.latex) {
        await resolveEntryFromLatex(sheet, existing, existing.latex);
      } else {
        showToast("Write an equation in the card first.");
      }
      return;
    }
    const b = getGroupBounds(card.strokes);
    const pad = 20, scale = 2.0;
    const out = document.createElement("canvas");
    out.width = Math.max(64, Math.round((b.w + pad * 2) * scale));
    out.height = Math.max(48, Math.round((b.h + pad * 2) * scale));
    const octx = out.getContext("2d");
    octx.fillStyle = "#ffffff";
    octx.fillRect(0, 0, out.width, out.height);
    octx.save();
    octx.scale(scale, scale);
    octx.translate(-b.x + pad, -b.y + pad);
    for (const s of card.strokes) drawSmoothStroke(octx, s, "#000000");
    octx.restore();
    const dataUrl = out.toDataURL("image/png");

    const initialLabel = getOcrLoadingLabel();
    let entry = sheet.entries.find((e) => e.id === card.entryId);
    if (!entry) {
      entry = {
        id: uid("eq"),
        sourceType: "scratchpad",
        cardId: card.id,
        status: "loading",
        loadingText: initialLabel,
        operation: "EVALUATION",
        latex: "",
        exactLatex: "",
        approx: "",
        steps: [],
        engineLabel: "",
        ocrMs: 0,
        solveMs: 0,
        totalMs: 0,
        error: "",
        timestamp: Date.now(),
      };
      card.entryId = entry.id;
      sheet.entries.unshift(entry);
    } else {
      entry.status = "loading";
      entry.loadingText = initialLabel;
      entry.timestamp = Date.now();
    }
    sheet.selectedEntryId = entry.id;
    updateCardStrip(sheet, card);
    renderInspector();
    await runOcrAndSolveForEntry(sheet, entry, dataUrl);
  }

  // ===================================================================
  // MODEL LOAD STATE & TIMING FEEDBACK HELPERS
  // ===================================================================
  function isModelInstalledById(modelId) {
    return Boolean(state.modelsStatus?.models?.find((m) => m.id === modelId && m.installed));
  }

  function isModelLoaded(modelId) {
    if (!state.modelsStatus || !modelId) return false;
    if (modelId === "texteller") return Boolean(state.modelsStatus.texteller_loaded);
    return state.modelsStatus.running_llama_model === modelId;
  }

  function markModelLoaded(modelId) {
    if (!state.modelsStatus || !modelId) return;
    if (modelId === "texteller") {
      state.modelsStatus.texteller_loaded = true;
    } else {
      state.modelsStatus.running_llama_model = modelId;
    }
    if (state.modelsStatus.active_engine === modelId) {
      state.modelsStatus.active_model_loaded = true;
    }
  }

  function getOcrLoadingLabel() {
    const activeId = state.modelsStatus?.active_engine || "texteller";
    if (!isModelLoaded(activeId)) return "Preparing model…";
    if (activeId.includes("qwen") || activeId.includes("glm")) return "Thinking…";
    return "Reading…";
  }

  function getRepairLoadingLabel(entry) {
    const targetId = entry?.cropDataUrl && isModelInstalledById("qwen35_vl") ? "qwen35_vl" : "qwen_repair";
    if (!isModelLoaded(targetId)) return "Preparing model…";
    return "Thinking…";
  }

  function formatSolveMs(ms) {
    const n = Math.round(Number(ms) || 0);
    return n > 0 ? `${n.toLocaleString()} ms` : "";
  }

  function formatSolveTime(ms) {
    const n = Number(ms) || 0;
    if (n <= 0) return "";
    if (n >= 100) {
      const sec = (n / 1000).toFixed(1);
      return `${sec}s`;
    }
    return `${Math.round(n)} ms`;
  }

  function appendMetaWithTimeBadge(container, prefixText, ms, suffixText) {
    container.innerHTML = "";
    const parts = [];
    if (prefixText) parts.push(prefixText);
    const timeText = formatSolveTime(ms);
    if (parts.length) {
      container.appendChild(document.createTextNode(parts.join(" · ")));
    }
    if (timeText) {
      if (container.childNodes.length) container.appendChild(document.createTextNode(" · "));
      const badge = document.createElement("span");
      badge.className = "solve-time-badge";
      badge.textContent = timeText;
      container.appendChild(badge);
    }
    if (suffixText) {
      if (container.childNodes.length) container.appendChild(document.createTextNode(" · "));
      container.appendChild(document.createTextNode(suffixText));
    }
  }

  // ===================================================================
  // SHARED OCR & SYMPY SOLVE PIPELINE
  // ===================================================================
  async function runOcrAndSolveForEntry(sheet, entry, dataUrl) {
    entry.cropDataUrl = dataUrl;
    const activeId = state.modelsStatus?.active_engine || "texteller";
    try {
      const recResp = await fetch("/api/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl }),
      });
      const rec = await recResp.json();
      if (rec.status === "model_not_installed" || rec.status === "llama_missing") {
        entry.status = rec.status;
        entry.error = rec.error;
        syncViewsForEntry(sheet, entry);
        openModelModal();
        return;
      }
      if (!recResp.ok || rec.status === "error") throw new Error(rec.detail || rec.error || "Recognition failed");

      markModelLoaded(activeId);
      entry.latex = cleanDisplayLatex(rec.latex || "");
      entry.engineLabel = rec.engine_label || "";
      entry.reasoning = rec.reasoning || "";
      entry.ocrMs = Number(rec.ocr_ms) || 0;
      entry.loadingText = "Solving…";
      syncViewsForEntry(sheet, entry);
      await resolveEntryFromLatex(sheet, entry, entry.latex, { isAfterOcr: true });
    } catch (err) {
      entry.status = "error";
      entry.error = err.message || "Error";
      syncViewsForEntry(sheet, entry);
    }
  }

  async function resolveEntryFromLatex(sheet, entry, latex, opts = {}) {
    entry.latex = cleanDisplayLatex(latex);
    entry.status = "loading";
    entry.loadingText = "Solving…";
    if (!opts.isAfterOcr) entry.ocrMs = 0;
    syncViewsForEntry(sheet, entry);
    try {
      const resp = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ latex: entry.latex }),
      });
      const data = await resp.json();
      const solveMs = Number(data?.timing?.total_ms) || 0;
      entry.solveMs = solveMs;
      entry.totalMs = (opts.isAfterOcr ? (Number(entry.ocrMs) || 0) : 0) + solveMs;
      if (!resp.ok || data.status === "error") {
        entry.status = "error";
        entry.operation = data.operation || "PARSE / SOLVE ERROR";
        entry.error = data.exact_str || data.detail || data.error || "Parse error";
        entry.exactLatex = "";
        entry.approx = "";
        entry.steps = [];
        entry.timestamp = Date.now();
      } else {
        entry.status = "ok";
        entry.operation = data.operation || "SOLVED EQUATION";
        entry.exactLatex = data.exact_latex || "";
        entry.approx = data.approx || "";
        entry.steps = Array.isArray(data.ast_steps) ? data.ast_steps : [];
        entry.error = "";
        entry.timestamp = Date.now();
      }
    } catch (err) {
      entry.status = "error";
      entry.operation = "PARSE / SOLVE ERROR";
      entry.error = err.message || "Solve failed";
      entry.exactLatex = "";
      entry.approx = "";
      entry.steps = [];
      entry.timestamp = Date.now();
    }
    syncViewsForEntry(sheet, entry);
  }

  async function repairEntryWithQwen(sheet, entry) {
    if (!entry?.latex) return;
    const prevLatex = cleanDisplayLatex(entry.latex).trim();
    const prevSnapshot = {
      status: entry.status,
      error: entry.error,
      operation: entry.operation,
      exactLatex: entry.exactLatex,
      approx: entry.approx,
      steps: entry.steps,
      loadingText: entry.loadingText,
    };
    const loadingLabel = getRepairLoadingLabel(entry);
    const targetModelId = entry?.cropDataUrl && isModelInstalledById("qwen35_vl") ? "qwen35_vl" : "qwen_repair";
    inspQwenBtn.disabled = true;
    inspQwenBtn.textContent = loadingLabel;
    entry.status = "loading";
    entry.loadingText = loadingLabel;
    syncViewsForEntry(sheet, entry);
    try {
      const resp = await fetch("/api/repair-qwen", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          latex: entry.latex,
          error: prevSnapshot.error || "",
          image: entry.cropDataUrl || "",
        }),
      });
      const data = await resp.json();
      if (data.status === "model_not_installed" || data.status === "llama_missing") {
        Object.assign(entry, prevSnapshot);
        syncViewsForEntry(sheet, entry);
        showToast(data.error || "Qwen Repair is not installed yet.");
        openModelModal();
        return;
      }
      if (!resp.ok || data.status !== "ok") {
        Object.assign(entry, prevSnapshot);
        syncViewsForEntry(sheet, entry);
        showToast(data.detail || data.error || "Repair failed.");
        return;
      }
      markModelLoaded(targetModelId);
      const nextLatex = cleanDisplayLatex(data.repaired_latex || entry.latex).trim();
      const changed = Boolean(data.changed) || nextLatex !== prevLatex;
      entry.latex = nextLatex;
      entry.ocrMs = Number(data.repair_ms) || 0;
      const sr = data.solver_result;
      entry.solveMs = Number(sr?.timing?.total_ms) || 0;
      entry.totalMs = entry.ocrMs + entry.solveMs;
      if (sr && sr.status !== "error") {
        entry.status = "ok";
        entry.operation = sr.operation || entry.operation;
        entry.exactLatex = sr.exact_latex || "";
        entry.approx = sr.approx || "";
        entry.steps = Array.isArray(sr.ast_steps) ? sr.ast_steps : [];
        entry.error = "";
        entry.timestamp = Date.now();
      } else if (sr && sr.status === "error") {
        entry.status = "error";
        entry.operation = sr.operation || "PARSE / SOLVE ERROR";
        entry.error = sr.exact_str || sr.detail || sr.error || "Parse error";
        entry.exactLatex = "";
        entry.approx = "";
        entry.steps = [];
        entry.timestamp = Date.now();
      } else {
        Object.assign(entry, prevSnapshot);
      }
      syncViewsForEntry(sheet, entry);
      if (changed) {
        const tLabel = formatSolveTime(entry.totalMs);
        showToast(tLabel ? `Repaired with ${data.repaired_by || "Qwen"} (${tLabel})` : `Repaired with ${data.repaired_by || "Qwen"}`);
      } else {
        showToast("No change suggested — try editing LaTeX directly");
      }
    } catch (err) {
      Object.assign(entry, prevSnapshot);
      syncViewsForEntry(sheet, entry);
      showToast(`Repair failed: ${err.message}`);
    } finally {
      inspQwenBtn.disabled = false;
      inspQwenBtn.textContent = "Repair with Qwen";
    }
  }

  function syncViewsForEntry(sheet, entry) {
    if (sheet.id !== state.activeSheetId) return;
    if (sheet.type === "board") {
      if (entry.status === "ok") {
        entry.fadeEnd = performance.now() + 420;
        upsertAnswerElementForEntry(sheet, entry);
      }
      rebuildInlineAnswerTags();
      scheduleBoardRender();
    } else {
      const card = sheet.cards.find((c) => c.id === entry.cardId);
      if (card) updateCardStrip(sheet, card);
    }
    renderInspector();
  }

  function selectEntry(entryId, openDrawer = false) {
    const sheet = getActiveSheet();
    if (!sheet) return;
    sheet.selectedEntryId = entryId;
    if (openDrawer && !state.inspectorOpen) setInspectorOpen(true);
    if (sheet.type === "board") {
      for (const [id, el] of tagDomMap.entries()) {
        el.classList.toggle("selected", id === entryId);
      }
      scheduleBoardRender();
    } else {
      for (const c of sheet.cards) {
        c.el?.classList.toggle("selected", c.entryId === entryId);
      }
    }
    renderInspector();
  }

  // ===================================================================
  // ZONE D: RIGHT MATH TAPE & INSPECTOR
  // ===================================================================
  function syncQwenControls() {
    const has = isQwenInstalled();
    inspQwenBtn.hidden = !has;
    inspInstallQwenBtn.hidden = has;
  }

  function renderInspector() {
    const sheet = getActiveSheet();
    syncQwenControls();
    if (!sheet) return;

    const entry = sheet.entries.find((e) => e.id === sheet.selectedEntryId) || null;
    if (!entry || entry.status === "loading") {
      inspectorSelected.hidden = true;
      inspectorEmpty.hidden = false;
      if (entry?.status === "loading") {
        inspectorEmpty.innerHTML = `<span class="tag-spinner" style="width:18px;height:18px;"></span><p>${escapeHtml(entry.loadingText || "Solving…")}</p>`;
      } else {
        inspectorEmpty.innerHTML = `<div class="empty-glyph">∫</div><p>Solve an equation with <strong>Solve</strong> <kbd>M</kbd> on the Board or press <strong>▶</strong> in a Scratchpad card to inspect steps here.</p>`;
      }
    } else {
      inspectorSelected.hidden = false;
      inspectorEmpty.hidden = true;
      inspOpLabel.textContent = entry.operation || "SOLVED EQUATION";
      const engineShort = entry.engineLabel ? entry.engineLabel.split(" ")[0] : "";
      appendMetaWithTimeBadge(inspEngineTag, engineShort, entry.totalMs, formatTimeShort(entry.timestamp));
      if (entry.ocrMs > 0 && entry.solveMs > 0) {
        inspEngineTag.title = `Model: ${formatSolveMs(entry.ocrMs)} · SymPy: ${formatSolveMs(entry.solveMs)}`;
      } else if (entry.solveMs > 0) {
        inspEngineTag.title = `SymPy: ${formatSolveMs(entry.solveMs)}`;
      } else {
        inspEngineTag.title = "";
      }
      inspLatexInput.value = cleanDisplayLatex(entry.latex);
      renderLatexInto(inspExpr, cleanDisplayLatex(entry.latex), false);

      if (entry.status === "ok") {
        inspAnswer.innerHTML = "";
        const lines = splitAnswerLines(entry.exactLatex || entry.approx || "?");
        lines.forEach((part, idx) => {
          if (idx > 0) {
            const orEl = document.createElement("div");
            orEl.className = "insp-answer-or";
            orEl.textContent = "or";
            inspAnswer.appendChild(orEl);
          }
          const lineEl = document.createElement("div");
          lineEl.className = "insp-answer-line";
          renderLatexInto(lineEl, part, true);
          inspAnswer.appendChild(lineEl);
        });
        const approxText = formatApproxText(entry.approx);
        if (approxText && entry.approx !== entry.exactLatex) {
          inspApprox.textContent = approxText;
          inspApprox.hidden = false;
        } else {
          inspApprox.hidden = true;
        }
      } else {
        inspAnswer.innerHTML = `<span style="font-size:13px;color:var(--danger)">${escapeHtml(entry.error || "Could not solve")}</span>`;
        inspApprox.hidden = true;
      }

      inspSteps.innerHTML = "";
      const groupedSteps = groupDerivationSteps(entry.steps);
      if (entry.reasoning) {
        const rDet = document.createElement("details");
        rDet.className = "step-accordion";
        const rSum = document.createElement("summary");
        const rChev = document.createElement("span");
        rChev.className = "step-chevron";
        rChev.textContent = "▸";
        const rTitle = document.createElement("span");
        rTitle.className = "step-title-text";
        rTitle.textContent = "Vision reasoning";
        rSum.appendChild(rChev);
        rSum.appendChild(rTitle);
        const rBody = document.createElement("div");
        rBody.className = "step-content";
        rBody.style.whiteSpace = "pre-wrap";
        rBody.textContent = entry.reasoning;
        rDet.appendChild(rSum);
        rDet.appendChild(rBody);
        inspSteps.appendChild(rDet);
        inspSteps.hidden = false;
      }
      if (groupedSteps.length > 0) {
        inspSteps.hidden = false;
        groupedSteps.forEach((grp, idx) => {
          const det = document.createElement("details");
          det.className = "step-accordion";
          if (idx < 3 || groupedSteps.length <= 4) det.open = true;

          const sum = document.createElement("summary");
          const chev = document.createElement("span");
          chev.className = "step-chevron";
          chev.textContent = "▸";
          const titleSpan = document.createElement("span");
          titleSpan.className = "step-title-text";
          titleSpan.textContent = grp.title;
          if (window.renderMathInElement) {
            window.renderMathInElement(titleSpan, {
              delimiters: [
                { left: "$$", right: "$$", display: true },
                { left: "$", right: "$", display: false },
              ],
              throwOnError: false,
            });
          }
          sum.appendChild(chev);
          sum.appendChild(titleSpan);

          const content = document.createElement("div");
          content.className = "step-content";
          const joinedBody = formatStepBodyForNarrowPane(grp.bodyLines.join("\n"));
          content.innerHTML = formatStepBodyHtml(joinedBody);
          if (window.renderMathInElement) {
            window.renderMathInElement(content, {
              delimiters: [
                { left: "$$", right: "$$", display: true },
                { left: "$", right: "$", display: false },
              ],
              throwOnError: false,
            });
          }
          det.appendChild(sum);
          if (joinedBody) det.appendChild(content);
          inspSteps.appendChild(det);
        });
      } else if (!entry.reasoning) {
        inspSteps.hidden = true;
      }
    }

    // Live Math Tape (reverse chronological)
    const tapeEntries = [...sheet.entries].sort((a, b) => (b.timestamp || 0) - (a.timestamp || 0));
    tapeCount.textContent = String(tapeEntries.length);
    tapeSection.hidden = tapeEntries.length === 0;
    tapeList.innerHTML = "";
    for (const te of tapeEntries) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `tape-item${te.id === sheet.selectedEntryId ? " active" : ""}`;
      const exprEl = document.createElement("div");
      exprEl.className = "tape-item-expr";
      renderLatexInto(exprEl, cleanDisplayLatex(te.latex) || "Equation", false);
      const ansEl = document.createElement("div");
      ansEl.className = "tape-item-ans";
      if (te.status === "ok") renderLatexInto(ansEl, te.exactLatex || te.approx || "?", false);
      else ansEl.textContent = te.status === "loading" ? (te.loadingText || "Solving…") : "Error";
      const tm = document.createElement("div");
      tm.className = "tape-item-time";
      appendMetaWithTimeBadge(tm, te.operation || "SOLVED", te.totalMs, formatTimeShort(te.timestamp));
      btn.appendChild(exprEl);
      btn.appendChild(ansEl);
      btn.appendChild(tm);
      btn.addEventListener("click", () => selectEntry(te.id, true));
      tapeList.appendChild(btn);
    }
  }

  // ===================================================================
  // PROJECT SAVE / OPEN / EXPORT PNG / IMPORT IMAGE / CLEAR SHEET
  // ===================================================================
  function saveProject() {
    const payload = {
      version: 2,
      app: "InfiniteMath",
      theme: state.theme,
      paperStyle: state.paperStyle,
      activeSheetId: state.activeSheetId,
      sheets: state.sheets.map((s) => ({
        id: s.id,
        title: s.title,
        type: s.type,
        panX: s.panX,
        panY: s.panY,
        zoom: s.zoom,
        elements: s.elements,
        entries: s.entries.map(({ cropDataUrl: _c, ...rest }) => rest),
        selectedEntryId: s.selectedEntryId,
        cards: s.cards.map((c) => ({ id: c.id, strokes: c.strokes, entryId: c.entryId })),
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "infinitemath-project.json";
    a.click();
    URL.revokeObjectURL(url);
    showToast("Saved InfiniteMath project");
    closeAllPopovers();
  }

  function openProjectFile(file) {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const data = JSON.parse(String(reader.result));
        if (Array.isArray(data.sheets) && data.sheets.length > 0) {
          state.sheets = data.sheets.map((s) => ({
            id: s.id || uid("sh"),
            title: s.title || "Sheet",
            type: s.type === "scratchpad" ? "scratchpad" : "board",
            panX: Number(s.panX) || 0,
            panY: Number(s.panY) || 0,
            zoom: Math.max(0.5, Math.min(2.5, Number(s.zoom) || 1)),
            elements: Array.isArray(s.elements) ? s.elements : [],
            undoStack: [],
            redoStack: [],
            selectedIds: new Set(),
            entries: Array.isArray(s.entries) ? s.entries : [],
            selectedEntryId: s.selectedEntryId || null,
            cards: Array.isArray(s.cards)
              ? s.cards.map((c) => ({ id: c.id || uid("card"), strokes: c.strokes || [], undoStack: [], redoStack: [], entryId: c.entryId || null }))
              : [],
          }));
          if (data.theme) applyTheme(data.theme);
          if (data.paperStyle) applyPaperStyle(data.paperStyle);
          activateSheet(data.activeSheetId || state.sheets[0].id);
        } else if (Array.isArray(data.elements)) {
          // Backwards compatibility with older single-canvas projects
          const sheet = createSheet("board", "Imported Sheet");
          sheet.elements = data.elements;
          state.sheets = [sheet];
          activateSheet(sheet.id);
        } else {
          throw new Error("Unrecognized project format");
        }
        showToast("Opened project");
      } catch (err) {
        showToast(`Open failed: ${err.message}`);
      }
    };
    reader.readAsText(file);
  }

  function exportActivePng() {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board" || !sheet.elements.length) {
      showToast("Active board is empty");
      closeAllPopovers();
      return;
    }
    const b = getGroupBounds(sheet.elements);
    const pad = 40;
    const out = document.createElement("canvas");
    out.width = Math.max(200, Math.round(b.w + pad * 2));
    out.height = Math.max(120, Math.round(b.h + pad * 2));
    const octx = out.getContext("2d");
    octx.fillStyle = getThemeToken("--bg-canvas", "#0f1115");
    octx.fillRect(0, 0, out.width, out.height);
    octx.save();
    octx.translate(-b.x + pad, -b.y + pad);
    for (const el of sheet.elements) {
      if (el.type === "stroke") drawSmoothStroke(octx, el, resolveStrokeColor(el.color));
      else if (el.type === "shape") drawShape(octx, el, resolveStrokeColor(el.color));
      else if (el.type === "image") {
        const img = getLoadedImage(el.dataUrl);
        if (img) octx.drawImage(img, el.x, el.y, el.width, el.height);
      } else if (el.type === "answer") {
        octx.save();
        octx.fillStyle = getThemeToken("--accent-answer", "#2dd4bf");
        const fs = el.fontSize || 24;
        octx.font = `600 ${fs}px "Ink Free", "Segoe Print", "Bradley Hand", cursive`;
        octx.textBaseline = "top";
        octx.fillText(el.plainText || latexToPlainApprox(el.latex), el.x + 4, el.y + 4);
        octx.restore();
      }
    }
    octx.restore();
    const a = document.createElement("a");
    a.href = out.toDataURL("image/png");
    a.download = "infinitemath-board.png";
    a.click();
    showToast("Exported PNG");
    closeAllPopovers();
  }

  function importImageFile(file) {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board") {
      showToast("Switch to an Infinite Board tab to import images.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result);
      const img = new Image();
      img.onload = () => {
        const rect = canvasEl.getBoundingClientRect();
        const scale = Math.min(1, Math.min(520, rect.width * 0.6) / img.width);
        const w = img.width * scale, h = img.height * scale;
        const c = screenToWorld(sheet, rect.width * 0.5, rect.height * 0.5);
        pushBoardUndo(sheet);
        const item = { id: uid("img"), type: "image", dataUrl, x: c.x - w / 2, y: c.y - h / 2, width: w, height: h };
        sheet.elements.push(item);
        sheet.selectedIds = new Set([item.id]);
        setTool("select");
        scheduleBoardRender();
        showToast("Image imported — drag with Solve (M)");
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  }

  function clearActiveSheet() {
    const sheet = getActiveSheet();
    if (!sheet) return;
    if (sheet.type === "board") {
      pushBoardUndo(sheet);
      sheet.elements = [];
      sheet.selectedIds.clear();
      sheet.entries = [];
      sheet.selectedEntryId = null;
      sheet.panX = 0;
      sheet.panY = 0;
      sheet.zoom = 1.0;
      rebuildInlineAnswerTags();
      scheduleBoardRender();
    } else {
      sheet.cards = [createScratchpadCard()];
      sheet.entries = [];
      sheet.selectedEntryId = null;
      renderScratchpadCards();
    }
    renderInspector();
    showToast("Sheet cleared");
  }

  // ===================================================================
  // OFFLINE MODEL MANAGER
  // ===================================================================
  function updateEngineStatusPill(data) {
    const ready = Boolean(data && data.any_ocr_installed);
    const active = data?.models?.find((m) => m.active);
    let label = "Setup Needed";
    if (ready) {
      const name = (active?.name || data.active_engine || "").toLowerCase();
      if (name.includes("glm")) label = "GLM-OCR";
      else if (name.includes("qwen3.5") || name.includes("qwen35")) label = "Qwen3.5";
      else if (name.includes("texteller")) label = "TexTeller";
      else label = active?.name || "Ready";
    }
    const dot = document.getElementById("engine-status-dot");
    dot.classList.toggle("green", ready);
    dot.classList.toggle("amber", !ready);
    document.getElementById("engine-status-label").textContent = label;
    syncQwenControls();
  }

  async function refreshModelsStatus({ autoOpenIfEmpty = false } = {}) {
    try {
      const resp = await fetch("/api/models/status");
      if (!resp.ok) return null;
      const data = await resp.json();
      state.modelsStatus = data;
      updateEngineStatusPill(data);
      renderModelModal(data);
      if (data.download?.status === "downloading") startDownloadStream();
      if (autoOpenIfEmpty && !data.any_ocr_installed) openModelModal();
      return data;
    } catch (_err) {
      return null;
    }
  }

  function openModelModal() {
    modelModal.hidden = false;
    refreshModelsStatus();
  }

  function renderModelModal(data) {
    if (!data) return;
    const dirEl = document.getElementById("models-dir-text");
    if (dirEl) dirEl.textContent = data.models_dir ? `Saved in ${data.models_dir}` : "";

    const sys = data.system_specs || null;
    const specsEl = document.getElementById("sys-specs-line");
    if (specsEl && sys?.summary) {
      specsEl.textContent = sys.summary;
    }

    const dl = data.download || {};
    const anyDl = dl.status === "downloading";
    const list = document.getElementById("model-list");
    list.innerHTML = "";

    const cpuIconSvg = `<svg viewBox="0 0 24 24" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg>`;

    for (const m of data.models || []) {
      const compat = m.compat || { level: "ok", speed: "Normal" };
      const dotCls = compat.level === "no" ? "no" : compat.level === "warn" ? "warn" : "";

      const card = document.createElement("div");
      card.className = "model-card";
      const top = document.createElement("div");
      top.className = "model-card-top";
      const info = document.createElement("div");
      info.className = "model-info";
      const tr = document.createElement("div");
      tr.className = "model-title-row";
      tr.innerHTML = `<span class="model-name">${escapeHtml(m.name)}</span>`;

      if (dl.status === "downloading" && dl.model_id === m.id) {
        tr.innerHTML += `<span class="tag-badge amber">Downloading ${Math.round(dl.percent || 0)}%</span>`;
      } else if (m.active) {
        tr.innerHTML += `<span class="tag-badge active"><span class="pill-dot"></span>Active</span>`;
      } else if (m.installed) {
        tr.innerHTML += `<span class="tag-badge ready">Ready</span>`;
      }

      // Simple compatibility dot + expected speed (no super-highlighting)
      const compatEl = document.createElement("span");
      compatEl.className = "compat-meta";
      compatEl.title = compat.level === "ok" ? "Can run smoothly on this laptop" : compat.level === "warn" ? "May run slowly on this laptop" : "Not recommended for your current RAM";
      compatEl.innerHTML = `<span class="compat-dot ${dotCls}"></span><span>${escapeHtml(compat.speed || "")}</span>`;
      tr.appendChild(compatEl);
      info.appendChild(tr);

      const desc = document.createElement("p");
      desc.className = "model-desc";
      desc.textContent = m.description;
      info.appendChild(desc);

      // Clean compact chips: size ONLY + RAM chip
      const chips = document.createElement("div");
      chips.className = "model-chips";
      chips.innerHTML = `<span class="model-chip">${escapeHtml(formatBytes(m.total_size_bytes))}</span><span class="model-chip">${cpuIconSvg}<span>${escapeHtml(m.ram_note)}</span></span>`;
      info.appendChild(chips);

      const acts = document.createElement("div");
      acts.className = "model-actions";
      if (dl.status === "downloading" && dl.model_id === m.id) {
        const cb = document.createElement("button");
        cb.type = "button"; cb.className = "btn-model-remove model-btn-sm"; cb.textContent = "Cancel";
        cb.addEventListener("click", () => fetch("/api/models/download/cancel", { method: "POST" }));
        acts.appendChild(cb);
      } else if (!m.installed) {
        const db = document.createElement("button");
        db.type = "button";
        db.className = "btn-model-outline model-btn-sm";
        db.textContent = "Download";
        db.disabled = anyDl;
        db.addEventListener("click", () => startDownload(m.id));
        acts.appendChild(db);
      } else {
        if (m.role === "ocr" && !m.active) {
          const ab = document.createElement("button");
          ab.type = "button"; ab.className = "btn-model-outline model-btn-sm"; ab.textContent = "Set Active";
          ab.disabled = !m.can_activate;
          ab.addEventListener("click", () => setActiveModel(m.id));
          acts.appendChild(ab);
        }
        const xb = document.createElement("button");
        xb.type = "button"; xb.className = "btn-model-remove model-btn-sm"; xb.textContent = "Remove";
        xb.addEventListener("click", () => deleteModel(m));
        acts.appendChild(xb);
      }
      top.appendChild(info);
      top.appendChild(acts);
      card.appendChild(top);

      if (m.llama_missing) {
        const w = document.createElement("div");
        w.className = "model-warning-note";
        w.textContent = "Optional helper runtime not found on this machine.";
        card.appendChild(w);
      }
      if (dl.status === "downloading" && dl.model_id === m.id) {
        const pct = Math.max(0, Math.min(100, Number(dl.percent) || 0));
        const spd = dl.speed_bps > 0 ? `${(dl.speed_bps / 1e6).toFixed(1)} MB/s` : "Connecting…";
        const pw = document.createElement("div");
        pw.className = "model-progress-wrap";
        pw.innerHTML = `<div class="model-progress-track"><div class="model-progress-fill" style="width:${pct}%"></div></div><div class="model-progress-meta"><span>${escapeHtml(dl.filename || "")} (${dl.file_index || 1}/${dl.file_count || 1})</span><span>${escapeHtml(formatBytes(dl.downloaded_bytes))} / ${escapeHtml(formatBytes(dl.total_bytes))} · ${pct.toFixed(1)}% · ${escapeHtml(spd)}</span></div>`;
        card.appendChild(pw);
      }
      if (dl.status === "error" && dl.model_id === m.id && dl.error) {
        const er = document.createElement("div");
        er.style.cssText = "font-size:12px;color:var(--danger)";
        er.textContent = `Download error: ${dl.error}`;
        card.appendChild(er);
      }
      list.appendChild(card);
    }
  }

  async function startDownload(modelId) {
    try {
      const r = await fetch("/api/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Could not start download");
      startDownloadStream();
      refreshModelsStatus();
    } catch (err) { showToast(err.message); }
  }

  function stopDownloadListeners() {
    if (state.downloadSse) { state.downloadSse.close(); state.downloadSse = null; }
    if (state.downloadPollTimer) { clearInterval(state.downloadPollTimer); state.downloadPollTimer = null; }
  }

  function startDownloadStream() {
    stopDownloadListeners();
    try {
      const es = new EventSource("/api/models/download-progress?stream=1");
      state.downloadSse = es;
      es.onmessage = (evt) => {
        try {
          const dl = JSON.parse(evt.data);
          if (state.modelsStatus) { state.modelsStatus.download = dl; renderModelModal(state.modelsStatus); }
          if (dl.status !== "downloading") {
            stopDownloadListeners();
            if (dl.status === "completed") showToast(`${dl.model_name || "Model"} ready`);
            else if (dl.status === "error") showToast(`Download failed: ${dl.error}`);
            refreshModelsStatus();
          }
        } catch (_err) {}
      };
      es.onerror = () => {
        stopDownloadListeners();
        state.downloadPollTimer = setInterval(async () => {
          const s = await refreshModelsStatus();
          if (!s || s.download?.status !== "downloading") stopDownloadListeners();
        }, 1000);
      };
    } catch (_err) {}
  }

  async function setActiveModel(modelId) {
    const r = await fetch("/api/models/active", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    });
    const d = await r.json();
    if (!r.ok) { showToast(d.detail || "Switch failed"); return; }
    state.modelsStatus = d;
    updateEngineStatusPill(d);
    renderModelModal(d);
    showToast("Active OCR engine updated");
  }

  function closeConfirmModal() {
    clearModal.hidden = true;
    confirmAction = null;
  }

  function openConfirmModal({ title, message, confirmLabel = "Confirm", onConfirm, danger = true }) {
    clearModalTitle.textContent = title;
    clearModalDesc.textContent = message;
    clearContinueBtn.textContent = confirmLabel;
    clearContinueBtn.className = danger ? "btn-danger-solid" : "btn-secondary-modal";
    confirmAction = typeof onConfirm === "function" ? onConfirm : null;
    clearModal.hidden = false;
  }

  function deleteModel(m) {
    openConfirmModal({
      title: `Delete ${m.name}?`,
      message: `This will remove ${formatBytes(m.total_size_bytes)} of downloaded model files from your device. You can download it again anytime.`,
      confirmLabel: "Delete Model",
      danger: true,
      onConfirm: async () => {
        try {
          const r = await fetch(`/api/models/${encodeURIComponent(m.id)}`, { method: "DELETE" });
          const d = await r.json();
          if (!r.ok) { showToast(d.detail || "Delete failed"); return; }
          state.modelsStatus = d;
          updateEngineStatusPill(d);
          renderModelModal(d);
          showToast(`Deleted ${m.name}`);
        } catch (err) {
          showToast(err.message || "Delete failed");
        }
      },
    });
  }

  // ===================================================================
  // EVENT BINDINGS
  // ===================================================================
  document.querySelectorAll(".rail-btn[data-tool]").forEach((btn) => {
    if (btn.id === "tool-shape") return;
    btn.addEventListener("click", () => setTool(btn.dataset.tool));
  });

  // Shapes tool & flyout picker
  if (toolShapeBtn && shapesPopover) {
    toolShapeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const wasActive = state.tool === "shape";
      const open = shapesPopover.hidden || !wasActive;
      closeAllPopovers();
      setTool("shape");
      shapesPopover.hidden = !open;
      toolShapeBtn.setAttribute("aria-expanded", String(open));
    });
    document.querySelectorAll(".shape-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.shapeType = b.dataset.shape || "rect";
        document.querySelectorAll(".shape-btn").forEach((x) => x.classList.toggle("active", x === b));
        setTool("shape");
        closeAllPopovers();
      });
    });
  }

  // Ink popover (12 swatches + Hue slider + custom color + stroke slider)
  inkBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = inkPopover.hidden;
    closeAllPopovers();
    inkPopover.hidden = !open;
    inkBtn.setAttribute("aria-expanded", String(open));
  });
  document.querySelectorAll(".weight-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.penWeight = parseInt(b.dataset.weight, 10) || 3;
      updateInkIndicator();
    });
  });
  if (strokeWidthSlider) {
    strokeWidthSlider.addEventListener("input", () => {
      state.penWeight = Math.max(1, Math.min(14, parseInt(strokeWidthSlider.value, 10) || 3));
      updateInkIndicator();
    });
  }
  document.querySelectorAll(".swatch-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.inkChoice = b.dataset.ink;
      document.querySelectorAll(".swatch-btn").forEach((x) => x.classList.toggle("active", x === b));
      updateInkIndicator();
    });
  });
  if (inkHueSlider) {
    inkHueSlider.addEventListener("input", () => {
      state.inkHue = parseInt(inkHueSlider.value, 10) || 0;
      const lig = state.theme === "light" ? 42 : 62;
      state.inkChoice = hslToHex(state.inkHue, 90, lig);
      document.querySelectorAll(".swatch-btn").forEach((x) => x.classList.remove("active"));
      updateInkIndicator();
    });
  }
  if (inkCustomColor) {
    inkCustomColor.addEventListener("input", () => {
      state.inkChoice = inkCustomColor.value;
      document.querySelectorAll(".swatch-btn").forEach((x) => x.classList.remove("active"));
      updateInkIndicator();
    });
  }

  // Right Inspector Drawer drag-resize handle (260px - 580px)
  if (drawerResizeHandle) {
    let draggingDrawer = false;
    drawerResizeHandle.addEventListener("pointerdown", (e) => {
      if (!state.inspectorOpen) return;
      draggingDrawer = true;
      studioShell.classList.add("is-resizing-drawer");
      try { drawerResizeHandle.setPointerCapture(e.pointerId); } catch (_err) {}
      e.preventDefault();
    });
    drawerResizeHandle.addEventListener("pointermove", (e) => {
      if (!draggingDrawer) return;
      applyDrawerWidth(window.innerWidth - e.clientX);
      resizeBoardCanvas();
      redrawActiveScratchpad();
    });
    const endResize = (e) => {
      if (!draggingDrawer) return;
      draggingDrawer = false;
      studioShell.classList.remove("is-resizing-drawer");
      try { drawerResizeHandle.releasePointerCapture(e.pointerId); } catch (_err) {}
      resizeBoardCanvas();
      redrawActiveScratchpad();
    };
    drawerResizeHandle.addEventListener("pointerup", endResize);
    drawerResizeHandle.addEventListener("pointercancel", endResize);
  }
  if (inspectorDrawer) {
    inspectorDrawer.addEventListener("transitionend", (e) => {
      if (e.propertyName === "width") {
        resizeBoardCanvas();
        redrawActiveScratchpad();
      }
    });
  }

  // Tab add popover
  tabAddBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = newSheetPopover.hidden;
    closeAllPopovers();
    newSheetPopover.hidden = !open;
    tabAddBtn.setAttribute("aria-expanded", String(open));
  });
  document.getElementById("add-board-sheet").addEventListener("click", () => addSheet("board"));
  document.getElementById("add-scratchpad-sheet").addEventListener("click", () => addSheet("scratchpad"));

  // File menu popover
  fileMenuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = filePopover.hidden;
    closeAllPopovers();
    filePopover.hidden = !open;
    fileMenuBtn.setAttribute("aria-expanded", String(open));
  });
  document.getElementById("menu-new-sheet").addEventListener("click", () => addSheet("board"));
  document.getElementById("menu-open-project").addEventListener("click", () => { closeAllPopovers(); openProjectInput.value = ""; openProjectInput.click(); });
  document.getElementById("menu-save-project").addEventListener("click", saveProject);
  document.getElementById("menu-export-png").addEventListener("click", exportActivePng);
  document.getElementById("menu-import-image").addEventListener("click", () => { closeAllPopovers(); importImageInput.value = ""; importImageInput.click(); });

  openProjectInput.addEventListener("change", (e) => e.target.files?.[0] && openProjectFile(e.target.files[0]));
  importImageInput.addEventListener("change", (e) => e.target.files?.[0] && importImageFile(e.target.files[0]));

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".dropdown-wrap") && !e.target.closest(".rail-popover-wrap")) closeAllPopovers();
  });

  // Rail footer controls
  document.getElementById("paper-style-btn").addEventListener("click", () => {
    const order = ["grid", "ruled", "blank"];
    const next = order[(order.indexOf(state.paperStyle) + 1) % order.length];
    applyPaperStyle(next);
  });
  document.getElementById("theme-toggle-btn").addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  });
  document.getElementById("rail-models-btn").addEventListener("click", openModelModal);
  document.getElementById("engine-status-btn").addEventListener("click", openModelModal);

  // Topbar Inspector & Fullscreen
  inspectorToggleBtn.addEventListener("click", () => setInspectorOpen(!state.inspectorOpen));
  document.getElementById("inspector-collapse-btn").addEventListener("click", () => setInspectorOpen(false));
  document.getElementById("fullscreen-btn").addEventListener("click", toggleFullscreen);

  // Board micro-bar & selection actions
  undoBtn.addEventListener("click", boardUndo);
  redoBtn.addEventListener("click", boardRedo);
  zoomResetBtn.addEventListener("click", () => {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "board") return;
    sheet.zoom = 1.0;
    if (sheet.elements.length > 0) {
      const b = getGroupBounds(sheet.elements);
      const r = canvasEl.getBoundingClientRect();
      sheet.panX = r.width * 0.5 - (b.x + b.w * 0.5);
      sheet.panY = r.height * 0.5 - (b.y + b.h * 0.5);
    } else {
      sheet.panX = 0;
      sheet.panY = 0;
    }
    scheduleBoardRender();
  });
  document.getElementById("clear-sheet-btn").addEventListener("click", () => {
    openConfirmModal({
      title: "Clear active sheet?",
      message: "This will remove all strokes, images, and solved answers on this sheet. This cannot be undone.",
      confirmLabel: "Clear Sheet",
      danger: true,
      onConfirm: clearActiveSheet,
    });
  });
  clearCancelBtn.addEventListener("click", closeConfirmModal);
  clearContinueBtn.addEventListener("click", () => {
    const action = confirmAction;
    closeConfirmModal();
    if (action) action();
  });
  document.getElementById("sel-duplicate-btn").addEventListener("click", duplicateSelection);
  document.getElementById("sel-delete-btn").addEventListener("click", deleteSelection);

  // Scratchpad add equation
  document.getElementById("add-equation-btn").addEventListener("click", () => {
    const sheet = getActiveSheet();
    if (!sheet || sheet.type !== "scratchpad") return;
    const card = createScratchpadCard();
    sheet.cards.push(card);
    mountScratchpadCard(sheet, card);
    requestAnimationFrame(() => redrawActiveScratchpad());
  });

  // Inspector actions
  document.getElementById("insp-resolve-btn").addEventListener("click", () => {
    const sheet = getActiveSheet();
    const entry = sheet?.entries.find((e) => e.id === sheet.selectedEntryId);
    if (sheet && entry) resolveEntryFromLatex(sheet, entry, inspLatexInput.value.trim());
  });
  inspLatexInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      document.getElementById("insp-resolve-btn").click();
    }
  });
  inspQwenBtn.addEventListener("click", () => {
    const sheet = getActiveSheet();
    const entry = sheet?.entries.find((e) => e.id === sheet.selectedEntryId);
    if (sheet && entry) { entry.latex = inspLatexInput.value.trim() || entry.latex; repairEntryWithQwen(sheet, entry); }
  });
  inspInstallQwenBtn.addEventListener("click", openModelModal);

  document.getElementById("insp-copy-latex-btn").addEventListener("click", async () => {
    const sheet = getActiveSheet();
    const entry = sheet?.entries.find((e) => e.id === sheet.selectedEntryId);
    if (!entry?.latex) return;
    try { await navigator.clipboard.writeText(entry.latex); showToast("Copied LaTeX"); } catch (_e) { showToast("Copy failed"); }
  });
  document.getElementById("insp-copy-answer-btn").addEventListener("click", async () => {
    const sheet = getActiveSheet();
    const entry = sheet?.entries.find((e) => e.id === sheet.selectedEntryId);
    const val = entry?.exactLatex || entry?.approx || "";
    if (!val) return;
    try { await navigator.clipboard.writeText(val); showToast("Copied Answer"); } catch (_e) { showToast("Copy failed"); }
  });
  document.getElementById("insp-delete-entry-btn").addEventListener("click", () => {
    const sheet = getActiveSheet();
    if (!sheet || !sheet.selectedEntryId) return;
    const removedId = sheet.selectedEntryId;
    sheet.entries = sheet.entries.filter((e) => e.id !== removedId);
    sheet.selectedEntryId = sheet.entries[0]?.id || null;
    if (sheet.type === "board") {
      pushBoardUndo(sheet);
      sheet.elements = sheet.elements.filter((el) => !(el.type === "answer" && el.entryId === removedId));
      rebuildInlineAnswerTags();
      scheduleBoardRender();
    } else {
      for (const c of sheet.cards) {
        if (c.entryId === removedId) { c.entryId = null; updateCardStrip(sheet, c); }
      }
    }
    renderInspector();
    showToast("Entry deleted");
  });

  // Model modal close
  document.getElementById("model-close-btn").addEventListener("click", () => { modelModal.hidden = true; });
  document.getElementById("model-done-btn").addEventListener("click", () => { modelModal.hidden = true; });

  // Guide modal & section tabs
  const guideModal = document.getElementById("guide-modal");
  const helpCornerBtn = document.getElementById("help-corner-btn");
  function setGuideTab(tabKey) {
    document.querySelectorAll(".guide-tab").forEach((t) => {
      const active = t.dataset.guideTab === tabKey;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".guide-panel").forEach((p) => {
      p.hidden = p.dataset.guidePanel !== tabKey;
    });
  }
  function openGuideModal(tabKey = "usage") {
    if (!guideModal) return;
    setGuideTab(tabKey);
    guideModal.hidden = false;
  }
  if (helpCornerBtn) helpCornerBtn.addEventListener("click", () => openGuideModal("usage"));
  document.getElementById("guide-close-btn")?.addEventListener("click", () => { if (guideModal) guideModal.hidden = true; });
  document.getElementById("guide-done-btn")?.addEventListener("click", () => { if (guideModal) guideModal.hidden = true; });
  document.querySelectorAll(".guide-tab").forEach((t) => {
    t.addEventListener("click", () => setGuideTab(t.dataset.guideTab));
  });

  clearModal.addEventListener("click", (e) => { if (e.target === clearModal) closeConfirmModal(); });
  for (const m of [modelModal, guideModal].filter(Boolean)) {
    m.addEventListener("click", (e) => { if (e.target === m) m.hidden = true; });
  }

  // Paste image onto Board
  window.addEventListener("paste", (e) => {
    if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName || "")) return;
    for (const item of e.clipboardData?.items || []) {
      if (item.type.startsWith("image/")) { const f = item.getAsFile(); if (f) importImageFile(f); break; }
    }
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    const typing = ["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName || "");
    if (e.key === "Escape") {
      if (!clearModal.hidden) {
        closeConfirmModal();
        return;
      }
      modelModal.hidden = true;
      if (guideModal) guideModal.hidden = true;
      closeAllPopovers();
      const sheet = getActiveSheet();
      if (sheet && sheet.type === "board" && sheet.selectedIds.size) { sheet.selectedIds.clear(); scheduleBoardRender(); }
      return;
    }
    if (typing) return;

    if (e.key === "?" && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      if (guideModal && !guideModal.hidden) guideModal.hidden = true;
      else openGuideModal("usage");
      return;
    }

    if (e.code === "Space" && !state.spacePanActive) {
      state.spacePanActive = true;
      eraserCursorEl.hidden = true;
      updateBoardCursor("pan");
      e.preventDefault();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey) boardRedo(); else boardUndo();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); boardRedo(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d") { e.preventDefault(); duplicateSelection(); return; }
    if ((e.key === "Delete" || e.key === "Backspace") && getActiveSheet()?.selectedIds?.size) { e.preventDefault(); deleteSelection(); return; }

    if (!e.ctrlKey && !e.metaKey && !e.altKey) {
      const k = e.key.toLowerCase();
      if (k === "p") setTool("pen");
      else if (k === "e") setTool("eraser");
      else if (k === "s") setTool("select");
      else if (k === "h") setTool("pan");
      else if (k === "g") setTool("shape");
      else if (k === "m") setTool("solve");
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") { state.spacePanActive = false; updateBoardCursor(); }
  });

  // Keep canvas backing buffer locked 1:1 with visible layout across drawer toggle, resize & fullscreen
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      resizeBoardCanvas();
      redrawActiveScratchpad();
    });
    ro.observe(boardStage);
    ro.observe(scratchpadView);
  }

  window.addEventListener("resize", () => {
    resizeBoardCanvas();
    redrawActiveScratchpad();
  });

  // ===================================================================
  // INIT
  // ===================================================================
  const firstSheet = createSheet("board", "Sheet 1 • Board");
  state.sheets = [firstSheet];
  state.activeSheetId = firstSheet.id;

  applyDrawerWidth(state.drawerWidth);
  applyTheme(state.theme);
  applyPaperStyle(state.paperStyle);
  setTool("pen");
  setInspectorOpen(true);
  activateSheet(firstSheet.id);
  refreshModelsStatus({ autoOpenIfEmpty: true });
})();
