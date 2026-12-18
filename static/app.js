// ---- Theme toggle (manual override beats system dark/light) ----
(function initTheme() {
  const root = document.documentElement;
  const btn = document.getElementById("themeToggleBtn");
  const moonIcon = document.getElementById("themeIconMoon");
  const sunIcon = document.getElementById("themeIconSun");

  function systemPrefersDark() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }

  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    const isDark = theme === "dark";
    moonIcon.classList.toggle("hidden", isDark);
    sunIcon.classList.toggle("hidden", !isDark);
  }

  const saved = localStorage.getItem("theme");
  applyTheme(saved || (systemPrefersDark() ? "dark" : "light"));

  btn.addEventListener("click", () => {
    const current = root.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("theme", next);
  });
})();

let localStream = null;
let remoteStream = null;
let peerConnection = null;
let mediaRecorder = null;
let recordedChunks = [];
let ws = null;

// Live Voice Clone Detection State
let audioWs = null;
let detectionRecorder = null;
let isDetecting = false;
let detectionSessionId = null;
let detectionStartedForCurrentCall = false;

let myId = "peer_" + Math.random().toString(36).substring(2, 9);
let myName = "";
let currentTargetId = null;
let currentTargetName = "";

let callStartTime = null;
let callTimerInterval = null;
const callDurationEl = document.getElementById("callDuration");

function startCallTimer() {
  stopCallTimer();
  callStartTime = Date.now();
  if (!callDurationEl) return;
  callDurationEl.textContent = "00:00";
  callTimerInterval = setInterval(() => {
    const elapsed = Math.floor((Date.now() - callStartTime) / 1000);
    const mins = String(Math.floor(elapsed / 60)).padStart(2, "0");
    const secs = String(elapsed % 60).padStart(2, "0");
    callDurationEl.textContent = `${mins}:${secs}`;
  }, 1000);
}

function stopCallTimer() {
  if (callTimerInterval) {
    clearInterval(callTimerInterval);
    callTimerInterval = null;
  }
  callStartTime = null;
  if (callDurationEl) callDurationEl.textContent = "Connected";
}

// Force the active call screen outside the main app container
const activeCallScreen = document.getElementById("callView");

if (activeCallScreen && activeCallScreen.parentElement !== document.body) {
  document.body.appendChild(activeCallScreen);
}

const rtcConfig = {
  iceServers: [{ urls: "stun:stun.l.google.com:19302" }]
};


const muteBtn = document.getElementById("muteBtn");

let isMuted = false;

muteBtn.onclick = () => {
  if (!localStream) return;

  isMuted = !isMuted;

  localStream.getAudioTracks().forEach(track => {
    track.enabled = !isMuted;
  });

  muteBtn.classList.toggle("active", isMuted);

  muteBtn.querySelector(".control-icon").textContent =
    isMuted ? "🔇" : "🎙";

  muteBtn.querySelector(".control-label").textContent =
    isMuted ? "Unmute" : "Mute";
};
const speakerBtn = document.getElementById("speakerBtn");
const speakerLabel = document.getElementById("speakerLabel");
// Speaker is the default audio output
speakerBtn.classList.add("active");

speakerBtn.onclick = async () => {

  const audioElement = document.getElementById("remoteAudioPlayer");

  try {

    if (
      typeof navigator.mediaDevices !== "undefined" &&
      typeof navigator.mediaDevices.selectAudioOutput === "function"
    ) {

      const device = await navigator.mediaDevices.selectAudioOutput();

      if (
        typeof audioElement.setSinkId === "function"
      ) {
        await audioElement.setSinkId(device.deviceId);
      }

      speakerLabel.textContent = device.label
        ? device.label.substring(0, 18)
        : "Audio";

    } else {

      alert(
        "Audio output selection is not supported on this browser/device."
      );

    }

  } catch (error) {

    console.error("Audio output selection failed:", error);

  }
};
// UI Element Handles
const loginView = document.getElementById("loginView");
const lobbyView = document.getElementById("lobbyView");
const callView = document.getElementById("callView");
const incomingModal = document.getElementById("incomingModal");
const peerList = document.getElementById("peerList");
const networkStatus = document.getElementById("networkStatus");
const myIdentityBadge = document.getElementById("myIdentityBadge");
const activeCallerTitle = document.getElementById("activeCallerTitle");
const recordingStatus = document.getElementById("recordingStatus");
const remoteAudioPlayer = document.getElementById("remoteAudioPlayer");

// Detection UI Handles
const detectCloneBtn = document.getElementById("detectCloneBtn");
const detectionPanel = document.getElementById("detectionPanel");
const detectionStatusBadge = document.getElementById("detectionStatusBadge");
const detectionInitialState = document.getElementById("detectionInitialState");
const detectionScoresState = document.getElementById("detectionScoresState");
const realScoreText = document.getElementById("realScoreText");
const aiScoreText = document.getElementById("aiScoreText");
const realScoreBar = document.getElementById("realScoreBar");
const aiScoreBar = document.getElementById("aiScoreBar");
const chunksSeenInfo = document.getElementById("chunksSeenInfo");
const aiWarning = document.getElementById("aiWarning");
const detectionToggleBtn =
  document.getElementById("detectionToggleBtn");

let detectionPanelVisible = false;

// Initialize Signaling WebSocket
function initWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

  ws.onopen = () => {
    networkStatus.textContent = "Connected to Server";
    networkStatus.className = "badge connected";
  };

  ws.onclose = () => {
    networkStatus.textContent = "Disconnected";
    networkStatus.className = "badge disconnected";
  };

  ws.onmessage = async (event) => {
    const data = JSON.parse(event.data);

    switch (data.type) {
      case "peer_list":
        renderPeerList(data.peers);
        break;

      case "call_request":
        handleIncomingCall(data.from, data.name);
        break;

      case "call_accepted":
        initiateWebRTCOffer(data.from);
        break;

      case "call_rejected":
        alert("Call was declined.");
        resetToLobby();
        break;

      case "offer":
        handleOffer(data.from, data.sdp);
        break;

      case "answer":
        await peerConnection.setRemoteDescription(new RTCSessionDescription(data.sdp));
        activeCallerTitle.textContent = `In call with ${currentTargetName || "device"}`;
        startCallTimer();
        break;

      case "candidate":
        if (peerConnection && data.candidate) {
          await peerConnection.addIceCandidate(new RTCIceCandidate(data.candidate));
        }
        break;

      case "hangup":
        cleanUpCall();
        alert("The other user ended the call.");
        break;
    }
  };
}

// 1. Join Lobby & Request Mic Access
document.getElementById("joinBtn").onclick = async () => {
  const nameInput = document.getElementById("deviceNameInput").value.trim();
  if (!nameInput) return alert("Please enter a device name.");
  
  try {
    // Acquire local microphone
    localStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    myName = nameInput;
    
    ws.send(JSON.stringify({ type: "register", id: myId, name: myName }));
    
    myIdentityBadge.textContent = `${myName} (${myId.slice(-4)})`;
    loginView.classList.add("hidden");
    lobbyView.classList.remove("hidden");
  } catch (err) {
    alert("Microphone permission denied or HTTPS issue: " + err.message);
  }
};

// 2. Render Peers in Lobby
function renderPeerList(peers) {
  peerList.innerHTML = "";
  const otherPeers = peers.filter(p => p.id !== myId);

  if (otherPeers.length === 0) {
    peerList.innerHTML = `<li class="status-text" style="text-align:center; padding:10px;">No other devices in lobby. Open on PC 2 to join.</li>`;
    return;
  }

  otherPeers.forEach(peer => {
    const li = document.createElement("li");
    li.className = "peer-item";
    li.innerHTML = `
      <span class="peer-name">${peer.name}</span>
      <button onclick="requestCall('${peer.id}', '${peer.name}')">Call</button>
    `;
    peerList.appendChild(li);
  });
}

// 3. Initiate Call Request
window.requestCall = (targetId, targetName) => {

  if (!ws || ws.readyState !== WebSocket.OPEN) {
    alert("Not connected to server. Please wait a moment and try again.");
    return;
  }

  currentTargetId = targetId;
  currentTargetName = targetName;

  activeCallerTitle.textContent = `Calling ${targetName}...`;

  // Set caller avatar to first letter of target name
  const avatar = document.getElementById("activeCallerAvatar");

  if (avatar) {
    avatar.textContent = targetName.charAt(0).toUpperCase();
  }

  lobbyView.classList.add("hidden");
  callView.classList.remove("hidden");

  ws.send(JSON.stringify({
    type: "call_request",
    from: myId,
    name: myName,
    target: targetId
  }));
};

// 4. Handle Incoming Call Modal
function handleIncomingCall(fromId, fromName) {
  currentTargetId = fromId;

  document.getElementById("incomingCallerName").textContent = fromName;

  incomingModal.classList.remove("hidden");

  document.getElementById("acceptCallBtn").onclick = () => {
    incomingModal.classList.add("hidden");

    lobbyView.classList.add("hidden");
    callView.classList.remove("hidden");

    activeCallerTitle.textContent = `In call with ${fromName}`;
    document.getElementById("activeCallerAvatar").textContent =
  fromName.charAt(0).toUpperCase();

    startCallTimer();

    ws.send(JSON.stringify({
      type: "call_accepted",
      from: myId,
      target: fromId
    }));
  };

  document.getElementById("rejectCallBtn").onclick = () => {
    incomingModal.classList.add("hidden");

    ws.send(JSON.stringify({
      type: "call_rejected",
      from: myId,
      target: fromId
    }));

    currentTargetId = null;
  };
}

// 5. Setup WebRTC PeerConnection
function createPeerConnection() {
  peerConnection = new RTCPeerConnection(rtcConfig);

  // Send local microphone stream
  localStream.getTracks().forEach(track => {
    peerConnection.addTrack(track, localStream);
  });

  // Handle incoming remote audio stream (DOWNLINK)
  peerConnection.ontrack = (event) => {
    remoteStream = event.streams[0];

    remoteAudioPlayer.srcObject = remoteStream;

    console.log("[+] Received isolated Downlink stream from remote caller.");

    if (!detectionStartedForCurrentCall) {
      detectionStartedForCurrentCall = true;

      console.log("[+] Starting AI clone detection for this call.");

      setTimeout(() => {
        startDetection();
      }, 300);
    }
  };

  // ICE Candidate exchange
  peerConnection.onicecandidate = (event) => {
    if (event.candidate) {
      ws.send(JSON.stringify({
        type: "candidate",
        target: currentTargetId,
        candidate: event.candidate
      }));
    }
  };

  return peerConnection;
}

async function initiateWebRTCOffer(targetId) {
  createPeerConnection();
  const offer = await peerConnection.createOffer();
  await peerConnection.setLocalDescription(offer);

  ws.send(JSON.stringify({
    type: "offer",
    from: myId,
    target: targetId,
    sdp: offer
  }));
}

async function handleOffer(fromId, sdp) {
  createPeerConnection();
  await peerConnection.setRemoteDescription(new RTCSessionDescription(sdp));
  const answer = await peerConnection.createAnswer();
  await peerConnection.setLocalDescription(answer);

  ws.send(JSON.stringify({
    type: "answer",
    from: myId,
    target: fromId,
    sdp: answer
  }));
}

// Show / hide Live Voice Clone Detection UI
detectionToggleBtn.onclick = () => {

  detectionPanelVisible = !detectionPanelVisible;

  detectionPanel.classList.toggle(
    "hidden",
    !detectionPanelVisible
  );

  detectionToggleBtn.classList.toggle(
    "active",
    detectionPanelVisible
  );
};
// 7. LIVE VOICE CLONE DETECTION STREAMING & UI
detectCloneBtn.onclick = () => {
  if (isDetecting) {
    stopDetection();
  }
};

function startDetection() {

  if (isDetecting) {
    console.log("[!] Clone detection is already running.");
    return;
  }

  if (!remoteStream) {
    console.log("[!] Remote stream not available yet.");
    return;
  }

  detectionSessionId = "detect_" + myId + "_" + (currentTargetId || Date.now());
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const audioSocketUrl = `${protocol}//${window.location.host}/ws/audio/${detectionSessionId}`;

  try {
    // Explicitly pin the recording mimeType to WebM/Opus so the server-side
    // decoder (which is hardcoded to format="webm") always gets what it expects.
    // Without this, the browser may silently pick MP4/AAC or another container instead.
    const preferredMimeTypes = [
      "audio/webm;codecs=opus",
      "audio/webm",
    ];
    const chosenMimeType = preferredMimeTypes.find(t => MediaRecorder.isTypeSupported(t));
    if (!chosenMimeType) {
      alert("This browser doesn't support WebM/Opus recording, which the clone detector requires.");
      return;
    }

    audioWs = new WebSocket(audioSocketUrl);
    audioWs.binaryType = "blob";

    audioWs.onopen = () => {
      console.log(`[+] Dedicated audio detection socket connected: ${detectionSessionId} (mimeType: ${chosenMimeType})`);

      // Start streaming downlink audio in ~1s binary chunks
      detectionRecorder = new MediaRecorder(remoteStream, { mimeType: chosenMimeType });
      detectionRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0 && audioWs && audioWs.readyState === WebSocket.OPEN) {
          audioWs.send(e.data);
        }
      };
      detectionRecorder.start(1000);

      isDetecting = true;
      detectCloneBtn.textContent = "Stop Detection";
      detectCloneBtn.classList.add("active");
      detectCloneBtn.classList.remove("hidden");

      // Reset detection content state.
// Visibility is controlled only by the Detection button.
detectionInitialState.classList.remove("hidden");
detectionScoresState.classList.add("hidden");

detectionStatusBadge.textContent = "Streaming Audio...";
detectionStatusBadge.className = "detection-badge detecting";
      detectionStatusBadge.textContent = "Streaming Audio...";
      detectionStatusBadge.className = "detection-badge detecting";
    };

    audioWs.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "clone_score") {
          updateDetectionUI(msg);
        }
      } catch (err) {
        console.error("[!] Error parsing detection score message:", err);
      }
    };

    audioWs.onerror = (err) => {
      console.error("[!] Audio detection WebSocket error:", err);
    };

    audioWs.onclose = () => {
      console.log("[*] Audio detection socket closed.");
      stopDetectionUI();
    };

  } catch (err) {
    alert("Failed to start voice clone detection: " + err.message);
  }
}

function updateDetectionUI(data) {
  // Reveal score meters and transition badge to live
  detectionInitialState.classList.add("hidden");
  detectionScoresState.classList.remove("hidden");
  detectionStatusBadge.textContent = "Live Scoring";
  detectionStatusBadge.className = "detection-badge live";

  const realPct = Number(data.real_pct).toFixed(1);
  const aiPct = Number(data.ai_pct).toFixed(1);

  realScoreText.textContent = `${realPct}%`;
  aiScoreText.textContent = `${aiPct}%`;
  const aiScore = Number(data.ai_pct);

if (aiScore > 45) {
  aiWarning.classList.remove("hidden");
} else {
  aiWarning.classList.add("hidden");
}

  realScoreBar.style.width = `${Math.max(2, Math.min(98, data.real_pct))}%`;
  aiScoreBar.style.width = `${Math.max(2, Math.min(98, data.ai_pct))}%`;

  const count = data.chunks_seen || 0;
  chunksSeenInfo.textContent = `Confidence refined over ${count} window${count === 1 ? '' : 's'} (EMA smoothed)`;
}

function stopDetection() {
  if (detectionRecorder && detectionRecorder.state !== "inactive") {
    try {
      detectionRecorder.stop();
    } catch (e) {}
  }
  detectionRecorder = null;

  if (audioWs) {
    try {
      audioWs.close();
    } catch (e) {}
    audioWs = null;
  }

  stopDetectionUI();
}

function stopDetectionUI() {

  isDetecting = false;
  detectionPanelVisible = false;

  detectCloneBtn.textContent = "Start Detection";
  detectCloneBtn.classList.remove("active");
  detectCloneBtn.classList.add("hidden");

  detectionPanel.classList.add("hidden");
  detectionScoresState.classList.add("hidden");
  detectionInitialState.classList.remove("hidden");

  detectionStatusBadge.className = "detection-badge detecting";
  detectionStatusBadge.textContent = "Streaming Audio...";
  detectionToggleBtn.classList.remove("active");
}

// 8. Hangup and Cleanup
document.getElementById("hangupBtn").onclick = () => {
  if (currentTargetId) {
    ws.send(JSON.stringify({ type: "hangup", target: currentTargetId }));
  }
  cleanUpCall();
};

function cleanUpCall() {

  stopCallTimer();
  stopDetection();

  detectionStartedForCurrentCall = false;

  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
  }

  if (peerConnection) {
    peerConnection.close();
    peerConnection = null;
  }

  remoteStream = null;
  remoteAudioPlayer.srcObject = null;

  currentTargetId = null;
  currentTargetName = "";

  resetToLobby();
}

function resetToLobby() {
  stopDetection();
  callView.classList.add("hidden");
  incomingModal.classList.add("hidden");
  lobbyView.classList.remove("hidden");
}

// Start WebSocket connection on page load
initWebSocket();