/** Flow definitions + live state for pipeline flowcharts */

export const FRAMEWORK_META = {
  autogen: {
    label: "AutoGen",
    color: "autogen",
    desc: "Actor runtime — data engineer auto-fixes audio, clinical reviewer extracts JSON",
    nodes: [
      { id: "start", label: "Start" },
      { id: "preprocess", label: "Preprocess" },
      { id: "whisper", label: "Local Whisper" },
      { id: "actors", label: "Actor msgs" },
      { id: "ner", label: "GPT NER" },
      { id: "risk", label: "Risk assess" },
      { id: "validate", label: "Validate" },
      { id: "report", label: "Report" },
    ],
  },
  langgraph: {
    label: "LangGraph",
    color: "langgraph",
    desc: "Strict graph — validate → retry extract if schema fails",
    nodes: [
      { id: "start", label: "Compile" },
      { id: "transcribe", label: "transcribe" },
      { id: "linguistics_qa", label: "linguistics" },
      { id: "extract", label: "extract" },
      { id: "validate", label: "enrich+validate" },
      { id: "format", label: "format" },
      { id: "report", label: "Report" },
    ],
    retryLoop: { from: "validate", to: "extract", label: "retry" },
  },
  crewai: {
    label: "CrewAI",
    color: "crewai",
    desc: "3-role medical board — translator → informatician → editor",
    nodes: [
      { id: "start", label: "Start" },
      { id: "preprocess", label: "Preprocess" },
      { id: "whisper", label: "Local Whisper" },
      { id: "crew", label: "4-agent crew" },
      { id: "risk", label: "Rule enrich" },
      { id: "validate", label: "Validate" },
      { id: "report", label: "Report" },
    ],
  },
};

export function stepToNode(step, framework) {
  const map = {
    upload: "start",
    preprocess: "preprocess",
    whisper: "whisper",
    ner: framework === "langgraph" ? "extract" : "ner",
    pipeline: "start",
    "graph:transcribe": "transcribe",
    "graph:linguistics_qa": "linguistics_qa",
    "graph:extract": "extract",
    "graph:link_evidence": "link_evidence",
    "graph:assess_risk": "assess_risk",
    "graph:validate": "validate",
    "graph:format": "format",
    "graph:fail": "validate",
    actor: "actors",
    crew: "crew",
    risk: "risk",
  };
  if (map[step]) return map[step];
  if (step.startsWith("graph:")) return step.split(":")[1];
  return step;
}

export function renderFlowchart(framework, st) {
  const meta = FRAMEWORK_META[framework];
  if (!meta) return "";
  const active = st.activeNode;
  const done = new Set(st.doneNodes || []);
  const isError = st.status === "error";

  let html = '<div class="flowchart">';
  meta.nodes.forEach((node, i) => {
    let cls = "flow-node pending";
    if (done.has(node.id)) cls = "flow-node done";
    if (active === node.id) cls = isError ? "flow-node error" : "flow-node active";
    if (node.id === "report" && st.status === "done") cls = "flow-node done";

    html += `<div class="${cls}" data-node="${node.id}">${node.label}</div>`;
    if (i < meta.nodes.length - 1) {
      html += '<span class="flow-arrow">→</span>';
      if (meta.retryLoop && node.id === "validate") {
        html += `<span class="flow-retry">↩ retry</span><span class="flow-arrow">·</span>`;
      }
    }
  });
  return html + "</div>";
}

export function computeStepProgress(framework, doneNodes) {
  const total = FRAMEWORK_META[framework]?.nodes.length || 1;
  return Math.min(100, Math.round(((doneNodes || []).length / total) * 100));
}
