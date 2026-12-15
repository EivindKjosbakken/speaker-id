// The people picker, and the ✗ Wrong button that reveals one.
//
// Both listeners are delegated from `document`, so they keep working on every
// card htmx swaps in — a listener bound to the elements themselves would be
// thrown away with the fragment they were attached to.

// A card is "dirty" while the person is using it: focus inside it, a person
// chosen, a name half-typed, or audio playing. The background re-score is
// allowed to replace any other card out from under them, but never one of
// these — that is what made the page feel like it kept reloading. A dirty card
// keeps what it has and gets a badge instead; saving it redraws it anyway.
function isDirty(card) {
  if (!card) return false;
  if (card.classList.contains("saved")) return true;
  if (card.contains(document.activeElement) && document.activeElement !== document.body) {
    return true;
  }
  // A suggested card comes out of the server with a name already selected, so
  // "something is chosen" is not the test — "chosen something else" is.
  const select = card.querySelector("select.person-select");
  if (select) {
    const original = Array.from(select.options).find((o) => o.defaultSelected);
    if (select.value !== (original ? original.value : "")) return true;
  }
  const box = card.querySelector("input.new-name");
  if (box && !box.disabled && box.value.trim()) return true;
  return Array.from(card.querySelectorAll("audio")).some((a) => !a.paused && !a.ended);
}

function markStale(card) {
  if (card.querySelector(".stale-badge")) return;
  const badge = document.createElement("button");
  badge.type = "button";
  badge.className = "stale-badge";
  badge.textContent = "score updated — refresh this card";
  const id = card.id.replace(/^card-/, "").split("-");
  badge.setAttribute("hx-get", "/partials/card/" + id[0] + "/" + id.slice(1).join("-"));
  badge.setAttribute("hx-target", "closest .review-card");
  badge.setAttribute("hx-swap", "outerHTML");
  card.appendChild(badge);
  if (window.htmx) window.htmx.process(badge);
}

// --------------------------------------------------------------------------
// Scroll anchoring.
//
// A card that settles *above* what you are reading changes height, and the page
// slides down under the cursor — "skipping downwards". Chrome's `overflow-anchor`
// would absorb that; Safari has no such thing, so the page does it itself: before
// any swap it notes where a card near the top of the viewport is, and afterwards
// scrolls by exactly however far that card moved. Nothing above the fold can push
// the reading position again.
//
// The anchor is remembered by *id*, not by node, because the swap may well replace
// the node it is anchored to — the replacement carries the same id.
let anchor = null;
let heights = null;

function takeAnchor() {
  if (anchor) return; // one anchor per response, taken at the first swap of it
  const cards = Array.from(document.querySelectorAll(".review-card"));
  heights = new Map();
  const candidates = [];
  for (const card of cards) {
    if (card.hidden) continue;
    const top = card.getBoundingClientRect().top;
    heights.set(card.id, card.offsetHeight);
    if (top >= 0 && candidates.length < 4) candidates.push({ id: card.id, top });
  }
  anchor = candidates.length ? candidates : null;
}

function releaseAnchor() {
  if (!anchor) return;
  for (const { id, top } of anchor) {
    const node = document.getElementById(id);
    // gone, or taken out of the layout: it can no longer say where it is
    if (!node || node.hidden || !node.getClientRects().length) continue;
    const moved = node.getBoundingClientRect().top - top;
    if (Math.abs(moved) > 0.5) window.scrollBy(0, moved);
    break;
  }
  anchor = null;
}

// A card the sweep has settled is replaced by a one-line note. Hold it at the
// height of the card it replaced so the fade itself moves nothing; it is taken
// out of the layout in one step at the end, with the scroll compensated.
function pinSettled() {
  if (!heights) return;
  for (const card of document.querySelectorAll(".review-card.resolved-away")) {
    const was = heights.get(card.id);
    if (was && !card.style.minHeight) card.style.minHeight = was + "px";
  }
  heights = null;
}

document.addEventListener("htmx:beforeSwap", takeAnchor);
document.addEventListener("htmx:oobBeforeSwap", takeAnchor);
document.addEventListener("htmx:afterSettle", () => {
  pinSettled();
  releaseAnchor();
  // a second pass after layout, for anything that settles a frame late
  requestAnimationFrame(() => {
    if (anchor) releaseAnchor();
  });
});

document.addEventListener("animationend", (event) => {
  const card = event.target;
  if (!card.classList || !card.classList.contains("resolved-away")) return;
  takeAnchor();
  card.hidden = true;
  card.style.minHeight = "";
  releaseAnchor();
});

document.addEventListener("htmx:oobBeforeSwap", (event) => {
  const target = event.detail.target;
  if (target && target.classList.contains("review-card") && isDirty(target)) {
    event.preventDefault();
    markStale(target);
  }
});

function newNameBox(select) {
  const picker = select.closest(".picker");
  return picker ? picker.querySelector("input.new-name") : null;
}

// "+ Add new speaker…" reveals the text box; any other choice hides it again.
// The box is disabled while hidden so an old value can never be submitted
// instead of the person just chosen.
document.addEventListener("change", (event) => {
  const select = event.target;
  if (!(select instanceof HTMLSelectElement) || !select.classList.contains("person-select")) {
    return;
  }
  const box = newNameBox(select);
  if (!box) return;
  const adding = select.value === "__new__";
  box.hidden = !adding;
  box.disabled = !adding;
  if (adding) {
    box.value = "";
    box.focus();
  }
});

// An attendee chip fills the picker in. If the calendar name is already a person
// in the database, choose them; if it is not, switch to "Add new speaker…" with
// the name typed in, because a name the calendar knows is usually spelled right.
document.addEventListener("click", (event) => {
  const chip = event.target.closest && event.target.closest("button.attendee-chip");
  if (!chip) return;
  const card = chip.closest(".review-card");
  const select = card && card.querySelector("select.person-select");
  if (!select) return;
  const wanted = (chip.dataset.name || "").trim().toLowerCase();
  const known = Array.from(select.options).find(
    (option) => option.value && option.value.toLowerCase() === wanted
  );
  const box = newNameBox(select);
  if (known) {
    select.value = known.value;
    if (box) {
      box.hidden = true;
      box.disabled = true;
    }
  } else {
    select.value = "__new__";
    if (box) {
      box.hidden = false;
      box.disabled = false;
      box.value = chip.dataset.name || "";
      box.focus();
    }
  }
});

document.addEventListener("click", (event) => {
  const button = event.target.closest && event.target.closest("button.wrong-toggle");
  if (!button) return;
  const form = button.closest("form");
  const picker = form && form.querySelector(".wrong-picker");
  if (!picker) return;
  picker.hidden = !picker.hidden;
  button.classList.toggle("active", !picker.hidden);
  const select = picker.querySelector("select.person-select");
  if (!picker.hidden && select) select.focus();
});

/* Transcript player: click a line to play from it; the line being spoken is highlighted. */
document.addEventListener("click", (event) => {
  const turn = event.target.closest(".turn[data-start]");
  if (!turn || event.target.closest("details, form, a, select, input")) return;
  const audio = document.getElementById("rec-audio");
  if (!audio) return;
  audio.currentTime = parseFloat(turn.dataset.start) || 0;
  audio.play();
});
document.addEventListener("timeupdate", (event) => {
  const audio = event.target;
  if (!audio || audio.id !== "rec-audio") return;
  const t = audio.currentTime;
  let current = null;
  const turns = document.querySelectorAll(".turn[data-start]");
  turns.forEach((turn) => { if (t >= parseFloat(turn.dataset.start)) current = turn; });
  if (current && t > parseFloat(current.dataset.end) + 1.5) current = null;
  turns.forEach((turn) => turn.classList.toggle("playing", turn === current));
  if (current && current !== audio._lastTurn) {
    audio._lastTurn = current;
    const r = current.getBoundingClientRect();
    if (r.top < 140 || r.bottom > window.innerHeight - 20) current.scrollIntoView({ block: "center", behavior: "smooth" });
  }
}, true);
document.addEventListener("pause", (event) => {
  if (event.target && event.target.id === "rec-audio") document.querySelectorAll(".turn.playing").forEach((t) => t.classList.add("paused"));
}, true);
document.addEventListener("play", (event) => {
  if (event.target && event.target.id === "rec-audio") document.querySelectorAll(".turn.paused").forEach((t) => t.classList.remove("paused"));
}, true);
