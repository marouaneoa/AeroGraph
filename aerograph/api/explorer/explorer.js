'use strict';

const form = document.getElementById('query-form');
const select = document.getElementById('investigation');
const question = document.getElementById('question');
const submit = document.getElementById('query-button');
const response = document.getElementById('response');
const state = document.getElementById('result-state');
const evidence = document.getElementById('evidence');
const evidenceCount = document.getElementById('evidence-count');
const related = document.getElementById('related');
const graphState = document.getElementById('graph-state');
const graphLegend = document.getElementById('graph-legend');
const fitGraph = document.getElementById('fit-graph');
let graph;

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function link(label, url, external = false) {
  const node = element('a', label);
  node.href = url;
  if (external) {
    node.target = '_blank';
    node.rel = 'noopener noreferrer';
  }
  return node;
}

async function getJSON(url, options) {
  const result = await fetch(url, options);
  if (!result.ok) {
    const error = await result.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'The request failed.');
  }
  return result.json();
}

function setResponseState(label, kind) {
  state.textContent = label;
  state.dataset.state = kind;
}

function showEvidence(citations) {
  evidence.replaceChildren();
  evidenceCount.textContent = citations.length ? String(citations.length) : '';
  if (!citations.length) {
    evidence.append(element('p', 'No cited excerpts for this response.', 'muted'));
  }
  for (const item of citations) {
    const card = element('article', '', 'citation');
    card.id = item.span_id;
    const label = item.source_type === 'asrs' ? 'NASA ASRS' : 'NTSB';
    const page = item.page ? ' · Page ' + item.page : '';
    const original = new URL(item.source_url);
    if (item.page) original.hash = 'page=' + item.page;
    const links = element('div', '', 'citation-links');
    links.append(
      link('Open primary source', original.href, true),
      link('Pinned text and offsets',
        '/api/v1/evidence/' + encodeURIComponent(item.source_id) + '/' + item.span_id, true),
    );
    card.append(
      element('h3', label + ' ' + item.source_id),
      element('small', item.section + page + ' · Version ' + item.document_version.slice(0, 12)),
      element('blockquote', item.verbatim_quote),
      links,
    );
    evidence.append(card);
  }
}

function showRelated(reports) {
  related.replaceChildren();
  related.hidden = !reports.length;
  for (const report of reports) {
    const item = element('li', '');
    const button = element('button', 'Read ASRS ' + report.asrs_acn, 'quiet');
    button.addEventListener('click', () => {
      question.value = 'What did ASRS ' + report.asrs_acn + ' report?';
      form.requestSubmit();
    });
    item.append(button);
    related.append(item);
  }
}

function clearGraph(message) {
  if (graph) {
    graph.destroy();
    graph = undefined;
  }
  graphState.textContent = message;
  graphLegend.hidden = true;
  fitGraph.hidden = true;
}

async function showGraph(caseId) {
  if (!caseId) {
    clearGraph('Enter one investigation ID or accession number to load the graph.');
    return;
  }
  const data = await getJSON('/api/v1/subgraph?center_id=' + encodeURIComponent(caseId));
  const visible = new Set(['Investigation', 'IncidentReport', 'OccurrenceCategory', 'HFACSFactor']);
  const topRelated = data.edges.filter(edge => edge.type === 'RELATED_REPORT')
    .sort((a, b) => b.props.score - a.props.score).slice(0, 3);
  const linked = new Set(topRelated.flatMap(edge => [edge.source, edge.target]));
  const cases = new Set(['Investigation', 'IncidentReport']);
  const nodes = data.nodes.filter(node => visible.has(node.type)
    && (!cases.has(node.type) || node.id === caseId || linked.has(node.id)));
  const ids = new Set(nodes.map(node => node.id));
  const edges = data.edges.filter(edge => ids.has(edge.source) && ids.has(edge.target)
    && (edge.type !== 'RELATED_REPORT' || topRelated.includes(edge)));
  if (!nodes.length) {
    clearGraph('No graph is available for this identifier.');
    return;
  }
  clearGraph('');
  const elements = nodes.map(node => ({
    data: { id: node.id, label: node.type === 'HFACSFactor' ? node.data.code : node.label,
      kind: node.type },
  })).concat(edges.map(edge => ({
    data: { id: edge.id, source: edge.source, target: edge.target, kind: edge.type,
      spanId: edge.props.evidence_span_ids?.[0] },
  })));
  graph = window.cytoscape({
    container: document.getElementById('graph'),
    elements,
    style: [
      { selector: 'node', style: {
        label: 'data(label)', 'font-size': 12, color: '#173443',
        'background-color': '#a6bac8', 'text-valign': 'bottom', 'text-margin-y': 6,
      } },
      { selector: 'node[kind = "Investigation"]', style: { 'background-color': '#176b69', width: 36, height: 36 } },
      { selector: 'node[kind = "IncidentReport"]', style: { 'background-color': '#b27037', width: 17, height: 17 } },
      { selector: 'node[kind = "HFACSFactor"]', style: { 'background-color': '#4977a6', shape: 'round-rectangle' } },
      { selector: 'node[kind = "OccurrenceCategory"]', style: { shape: 'diamond' } },
      { selector: 'edge', style: {
        width: 2, 'line-color': '#9fb2bd', 'target-arrow-color': '#9fb2bd',
        'target-arrow-shape': 'triangle', 'curve-style': 'bezier',
      } },
      { selector: 'edge[kind = "ENABLES"], edge[kind = "CONTRIBUTED_TO"]',
        style: { 'line-color': '#4977a6', 'target-arrow-color': '#4977a6', width: 3 } },
      { selector: 'edge[kind = "RELATED_REPORT"]',
        style: { 'line-color': '#b27037', 'line-style': 'dashed', 'target-arrow-shape': 'none' } },
    ],
    layout: {
      name: 'cose', animate: false, padding: 32, randomize: false,
      nodeDimensionsIncludeLabels: true, idealEdgeLength: () => 90,
    },
    maxZoom: 2,
    minZoom: .15,
  });
  graph.on('tap', 'edge', event => {
    const spanId = event.target.data('spanId');
    if (spanId) {
      const card = document.getElementById(spanId);
      if (card) {
        card.scrollIntoView({ block: 'nearest' });
      } else {
        window.open('/api/v1/evidence/' + encodeURIComponent(caseId) + '/' + spanId,
          '_blank', 'noopener,noreferrer');
      }
    }
  });
  fitGraph.hidden = false;
  graphLegend.hidden = false;
}

fitGraph.addEventListener('click', () => graph?.fit(undefined, 32));

select.addEventListener('change', () => {
  if (select.value) question.value = 'What caused ' + select.value + '?';
});

for (const button of document.querySelectorAll('[data-template]')) {
  button.addEventListener('click', () => {
    const caseId = select.value || 'DCA24MA063';
    question.value = button.dataset.template.replace('{}', caseId);
    question.focus();
  });
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  submit.disabled = true;
  setResponseState('Querying', 'loading');
  response.textContent = '';
  showEvidence([]);
  showRelated([]);
  clearGraph('Loading case graph…');
  const text = question.value;
  try {
    const data = await getJSON('/api/v1/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: text }),
    });
    setResponseState(data.is_abstention ? 'Abstained' : 'Evidence found',
      data.is_abstention ? 'abstained' : 'answered');
    response.textContent = data.is_abstention ? data.abstention_reason : data.answer;
    showEvidence(data.citations);
    showRelated(data.related_reports);
    const ids = [...new Set(text.toUpperCase().match(/\b(?:[A-Z]{3}\d{2}[A-Z]{2}\d{3}|\d{6,8})\b/g) || [])];
    try {
      await showGraph(ids.length === 1 ? ids[0] : null);
    } catch {
      clearGraph('The investigation graph could not be loaded.');
    }
  } catch (error) {
    setResponseState('Unavailable', 'error');
    response.textContent = error.message;
    clearGraph('Run another query to load the case graph.');
  } finally {
    submit.disabled = false;
  }
});

async function loadCatalog() {
  const note = document.getElementById('catalog-state');
  try {
    const cases = await getJSON('/api/v1/investigations');
    for (const investigation of cases) {
      const option = element('option', investigation.ntsb_id + ' · ' + investigation.location);
      option.value = investigation.ntsb_id;
      select.append(option);
    }
    if (!cases.length) note.textContent = 'No investigations are loaded.';
  } catch {
    note.textContent = 'The investigation catalog is temporarily unavailable.';
  }
}
loadCatalog();
