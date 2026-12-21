"use strict";
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const params = new URLSearchParams(location.search);
let zh = params.has("lang") ? params.get("lang") === "zh" : navigator.language.startsWith("zh");
const tr = (en, cn) => (zh ? cn : en);
const staticText = $$("[data-zh]").map((node) => [node, node.textContent]);
const names = () => ["FP32", "INT3", "INT2", tr("Ternary", "三值")];
function choose(selector, labels, active, action) {
  const root = $(selector);
  const prev = root.contains(document.activeElement);
  root.replaceChildren(
    ...labels.map((text, i) => {
      const b = document.createElement("button");
      b.textContent = text;
      b.setAttribute("aria-pressed", i === active);
      b.onclick = () => action(i);
      return b;
    }),
  );
  if (prev) root.children[active].focus({ preventScroll: true });
}
function summaries(selector, rows) {
  $(selector).innerHTML = rows
    .map(([label, s]) => '<div class="summary"><small>' + label + "</small><b>" + s + "</b></div>")
    .join("");
}

// A single synchronized video. Times are local to each segment in the player.
const movie = $("#motion video");
const cuts = [0, 8, 16, 23];
const clips = ["dance1_subject2", "fallAndGetUp1_subject4", "fallAndGetUp2_subject3"];
const colors = ["#f1f6ff", "#70ddff", "#88f1c8", "#ffc17a"];
const mb = ["34.79", "3.66", "2.56", "2.09"];
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
let scene = 0,
  frame = -1,
  resume = false,
  update = 0;
function motion() {
  choose(
    "#moves",
    tr(["Dance", "Fall & recover", "Failed recovery"], ["舞蹈", "摔倒与起身", "起身失败"]),
    scene,
    (i) => {
      scene = i;
      motion();
      movie.currentTime = cuts[scene];
      sync();
      if (!reduced) play();
    },
  );
  $("#legend").innerHTML = names()
    .map(
      (name, i) =>
        '<div style="--color:' +
        colors[i] +
        '"><strong>' +
        name +
        "</strong><span>" +
        mb[i] +
        " MiB</span></div>",
    )
    .join("");
  $("#heights").innerHTML = colors
    .map(
      (c) =>
        '<div style="--color:' +
        c +
        '"><small>' +
        tr("Pelvis height", "骨盆高度") +
        "</small><span></span></div>",
    )
    .join("");
  $("#clip").textContent = clips[scene] + " · " + ["12–20", "11–19", "12–19"][scene] + " s";
  $("#motion-note").textContent = [
    tr(
      "Compare hand and foot timing. Each camera follows its own robot.",
      "留意手脚的节奏差异。镜头分别跟随各自的机器人。",
    ),
    tr(
      "Slow down the landing to see how each policy restores balance.",
      "放慢落地过程，观察每个策略如何恢复平衡。",
    ),
    tr(
      "The ternary run terminates 2.96 s into this clip. Its panel freezes at that instant.",
      "三值策略在片段第 2.96 秒触发终止，右侧画面随即定格。",
    ),
  ][scene];
  $("#scrub").setAttribute("aria-label", tr("Playback position", "播放进度"));
  $("#speed").setAttribute("aria-label", tr("Playback speed", "播放速度"));
  $("#scrub").max = (cuts[scene + 1] - cuts[scene]) * 25 - 1;
  $("#end").textContent = (cuts[scene + 1] - cuts[scene]).toFixed(2) + " s";
  summaries(
    "#rates",
    names().map((n, i) => [n, ["100%", "100%", "97.40%", "98.83%"][i]]),
  );
  frame = -1;
  sync();
  icon();
}
function sync() {
  const t = Math.min(cuts[scene + 1] - 0.04, Math.max(cuts[scene], movie.currentTime));
  const i = Math.floor(t * 25 + 0.0001);
  if (frame === i) return;
  frame = i;
  $("#scrub").value = i - cuts[scene] * 25;
  $("#stamp").textContent = (i / 25 - cuts[scene]).toFixed(2);
  $("#stop").hidden = i < 474;
  $$("#heights span").forEach(
    (el, j) => (el.textContent = (heightCM[j][i] / 100).toFixed(2) + " m"),
  );
}
function icon() {
  $("#play").innerHTML =
    '<svg width="17" height="17" viewBox="0 0 16 16" fill="currentColor"><path d="' +
    (movie.paused ? "M4 2v12l10-6Z" : "M3 2h4v12H3zm6 0h4v12H9z") +
    '"/></svg>';
  $("#play").setAttribute("aria-label", movie.paused ? tr("Play", "播放") : tr("Pause", "暂停"));
}
function play() {
  movie.play().catch(icon);
}
function toggle() {
  if (movie.paused) play();
  else movie.pause();
}
function tick() {
  if (movie.paused) return;
  if (movie.currentTime >= cuts[scene + 1]) movie.currentTime = cuts[scene];
  sync();
  update = requestAnimationFrame(tick);
}
movie.onplay = () => {
  cancelAnimationFrame(update);
  icon();
  tick();
};
movie.onpause = icon;
movie.onseeked = sync;
movie.onended = () => {
  if (!$("#motion").hidden) {
    movie.currentTime = cuts[scene];
    play();
  }
};
$("#play").onclick = movie.onclick = toggle;
$("#speed").onclick = () => {
  movie.playbackRate = movie.playbackRate === 1 ? 0.5 : movie.playbackRate === 0.5 ? 0.25 : 1;
  $("#speed").textContent = movie.playbackRate + "×";
};
$("#scrub").onpointerdown = () => {
  resume = !movie.paused;
  movie.pause();
};
$("#scrub").oninput = (e) => {
  movie.currentTime = cuts[scene] + Number(e.target.value) / 25;
  sync();
};
function finishSeek() {
  if (resume) play();
  resume = false;
}
window.addEventListener("pointerup", finishSeek);
window.addEventListener("pointercancel", finishSeek);

// A and B share the same pixel coordinates and the teacher's display range.
const sets = window.localDepth || ["dog", "tokyo", "cat", "river", "city"];
const suffixes = ["fp", "int3", "int2", "ternary"];
const media = (name) => window.embedded?.[name] || "media/" + name;
let photo = 0,
  level = 1,
  blind = false,
  flipped = false,
  guess = null;
function resetQuiz() {
  blind = false;
  flipped = false;
  guess = null;
}
function slide() {
  $("#wipe").style.setProperty("--cut", $("#slider").value + "%");
}
$("#slider").oninput = slide;
function depth() {
  $("#slider").setAttribute("aria-label", tr("Depth comparison", "深度图分界线"));
  const labels = window.localDepth
    ? [tr("My image", "我的照片")]
    : tr(
        ["Dog", "Shibuya", "Cat", "Yosemite", "Tokyo at night"],
        ["狗", "涩谷", "猫", "优胜美地", "东京夜景"],
      );
  choose("#scenes", labels, photo, (i) => {
    photo = i;
    resetQuiz();
    depth();
  });
  $("#depth h1").textContent = tr(
    "Can you spot " + names()[level] + "?",
    "能看出哪边是" + names()[level] + "吗？",
  );
  const get = (k) => media(sets[photo] + "-" + k + ".webp");
  const l = flipped ? level : 0,
    r = flipped ? 0 : level;
  $("#photo").onload = function () {
    $("#wipe").style.aspectRatio = this.naturalWidth + "/" + this.naturalHeight;
  };
  $("#photo").src = get("rgb");
  $("#photo").alt = labels[photo];
  $("#left").src = get(suffixes[l]);
  $("#right").src = get(suffixes[r]);
  $("#a").textContent = blind ? "A" : names()[l];
  $("#b").textContent = blind ? "B" : names()[r];
  $("#left").alt = $("#a").textContent;
  $("#right").alt = $("#b").textContent;
  $("#blind").textContent = blind ? tr("Reveal", "揭晓") : tr("Blind test", "盲猜模式");
  $("#choices").hidden = !blind;
  $("#verdict").textContent = blind
    ? tr("Which side is " + names()[level] + "?", "哪边是" + names()[level] + "？")
    : guess === null
      ? ""
      : (guess === flipped ? tr("Correct! ", "猜对了！") : tr("Try again. ", "猜错了。")) +
        names()[level] +
        (flipped ? tr(" is A.", " 在 A 侧。") : tr(" is B.", " 在 B 侧。"));
  const root = $("#candidates");
  const active = root.contains(document.activeElement);
  root.replaceChildren(
    ...names().map((name, i) => {
      const el = document.createElement(i ? "button" : "div");
      el.innerHTML =
        "<b>" +
        name +
        "</b><span>" +
        ["99.22", "12.84", "14.02", "12.78"][i] +
        " MB</span><span>" +
        ["95.16", "94.29", "88.54", "82.79"][i] +
        "%</span>";
      if (i) {
        el.setAttribute("aria-pressed", i === level);
        el.onclick = () => {
          level = i;
          resetQuiz();
          depth();
        };
      }
      return el;
    }),
  );
  if (active) root.children[level].focus({ preventScroll: true });
}
$("#blind").onclick = () => {
  blind = !blind;
  if (blind) {
    flipped = Math.random() < 0.5;
    guess = null;
    $("#slider").value = 50;
    slide();
  }
  depth();
};
for (const key of ["A", "B"])
  $("#guess" + key).onclick = () => {
    guess = key === "A";
    blind = false;
    depth();
    $("#blind").focus({ preventScroll: true });
  };

// Mark the observed phrases only. Error counts come from the recorded normalizer.
let utterance = 0;
function speech() {
  choose(
    "#utterances",
    tr(
      ["Pronoun", "Missing word", "Title", "Exact match"],
      ["代词替换", "漏词", "称谓", "完全一致"],
    ),
    utterance,
    (i) => {
      utterance = i;
      speech();
    },
  );
  const row = speechSamples[utterance];
  $("#sample-id").textContent = "LibriSpeech / " + row.split + " / " + row.id;
  $("#duration").textContent = row.seconds.toFixed(2) + " s";
  $("#wave").innerHTML = row.wave
    .map((v, i) => {
      const h = 2 + v * 0.83;
      return (
        '<rect x="' +
        (i * 6 + 1) +
        '" y="' +
        (44 - h / 2) +
        '" width="4" height="' +
        h +
        '" rx="2" fill="' +
        (i % 12 === 0 ? "#88f1c8" : "#77c6ff") +
        '"/>'
      );
    })
    .join("");
  $("#reference").textContent = row.ref;
  $("#transcripts").innerHTML = row.pred
    .map((raw, i) => {
      let txt = raw;
      if (utterance === 0 && i === 1) txt = raw.replace(" you ", " <mark>you</mark> ");
      if (utterance === 1 && i === 2)
        txt = raw.replace("chance to", "chance <mark>− yet</mark> to");
      if (utterance === 2 && i < 2)
        txt = raw
          .replace(/S\. ?[Qq]uire/, "<mark>$&</mark>")
          .replace("return ", "<mark>return</mark> ");
      const n = row.edits[i];
      return (
        '<div class="result"><div><b>' +
        ["FP32", "INT3 G16", "INT3 G64"][i] +
        "</b> <small>" +
        ["75.57", "18.55", "16.20"][i] +
        " MB</small></div><p>" +
        txt +
        '</p><b class="edits ' +
        (n ? "miss" : "") +
        '">' +
        n +
        tr(n === 1 ? " error" : " errors", " 处错误") +
        "</b></div>"
      );
    })
    .join("");
  summaries(
    "#wer",
    ["FP32", "INT3 G16", "INT3 G64"].map((k, i) => [
      k + " · WER",
      ["7.50 / 16.49%", "8.31 / 18.55%", "8.95 / 21.05%"][i],
    ]),
  );
}
const pair = $("#pair");
const chapters = $$("#chapters button");
for (const button of chapters) {
  button.onclick = () => {
    pair.currentTime = Number(button.dataset.time);
    if (!reduced) pair.play().catch(() => {});
  };
}
function markChapter() {
  for (const [i, button] of chapters.entries()) {
    const active = pair.currentTime >= Number(button.dataset.time)
      && (i + 1 === chapters.length || pair.currentTime < Number(chapters[i + 1].dataset.time));
    button.setAttribute("aria-pressed", active);
  }
}
pair.ontimeupdate = markChapter;
markChapter();

function route() {
  const key = window.localDepth
    ? "depth"
    : ["transformer", "motion", "depth", "speech"].includes(location.hash.slice(1))
      ? location.hash.slice(1)
      : "transformer";
  for (const section of $$("main section")) section.hidden = section.id !== key;
  for (const a of $$("nav a")) {
    if (a.hash === "#" + key) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  if (key !== "transformer") pair.pause();
  else if (!reduced) pair.play().catch(() => {});
  if (key !== "motion") movie.pause();
  else if (!reduced) play();
  window.scrollTo(0, 0);
}
function language() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  for (const [el, text] of staticText) el.textContent = tr(text, el.dataset.zh);
  $("#lang").textContent = tr("中文", "English");
  for (const link of $$(".guide, footer a")) {
    link.href = link.href.replace(/README(?:_zh)?\.md/, tr("README.md", "README_zh.md"));
  }
  if (!window.localDepth) {
    motion();
    speech();
  }
  depth();
}
$("#lang").onclick = () => {
  zh = !zh;
  language();
};
window.addEventListener("hashchange", route);
language();
route();
