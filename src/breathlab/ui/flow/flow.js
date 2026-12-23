// Pipeline editor canvas (M8): Vue Flow inside NiceGUI.
// The graph comes from Python (breathlab.pipeline.editor.flow_graph); every edit is sent
// back as an event and applied there, after the compiler has accepted it. The client only
// refuses connections whose artefact types cannot match, so wrong drops never start.
import { reactive } from "vue";
import { VueFlow, Handle, MarkerType, Controls, Background, useVueFlow } from "breathlab-flow";

const STATE_ICON = {
  waiting: "schedule",
  running: "autorenew",
  done: "check",
  cached: "history",
  skipped: "remove",
  failed: "error",
  cancelled: "block",
};

// handle ids are "in:<input>" / "out:<output>"
const portName = (handle) => handle.slice(handle.indexOf(":") + 1);

const nodeMixin = {
  components: { Handle },
  props: ["id", "data", "selected"],
  inject: ["blFlow"],
  computed: {
    texts() {
      return this.blFlow.texts || {};
    },
    stateIcon() {
      return STATE_ICON[this.data.state] || "help_outline";
    },
    stateText() {
      return (this.texts.states || {})[this.data.state] || this.data.state;
    },
    classes() {
      return {
        "bl-flow-picked": this.blFlow.selected === this.id,
        "bl-flow-has-error": this.data.errors.length > 0,
        "bl-flow-descriptive": this.data.descriptive,
        ["bl-flow-st-" + this.data.state]: !!this.data.state,
      };
    },
    errorText() {
      return (this.texts.problems || "{n} problem(s)").replace("{n}", this.data.errors.length);
    },
  },
  methods: {
    compatible(port) {
      const dragged = this.blFlow.dragging;
      return dragged && dragged.nodeId !== this.id && port.accepts.includes(dragged.type);
    },
    portTitle(port, kind) {
      const extra = [];
      if (port.many) extra.push(this.texts.many);
      if (port.optional) extra.push(this.texts.optional);
      return `${kind} ${port.name}: ${port.type}` + (extra.length ? ` (${extra.join(", ")})` : "");
    },
  },
};

const HEAD = `
  <div class="bl-flow-head">
    <div class="bl-flow-title">{{ data.title }}</div>
    <div class="bl-flow-type">{{ data.step }}</div>
    <div class="bl-flow-line">
      <span v-if="data.state" class="bl-flow-state"><i class="material-icons">{{ stateIcon }}</i>{{ stateText }}</span>
      <span v-if="data.errors.length" class="bl-flow-err" :title="data.errors.join('\\n')">
        <i class="material-icons">error_outline</i>{{ errorText }}
      </span>
    </div>
  </div>`;

// inputs on the top edge, outputs on the bottom edge (layout: editor.flow_graph)
const IN = `
  <div class="bl-flow-ports">
    <div v-for="p in data.inputs" :key="'in:' + p.name" class="bl-flow-port"
         :class="{ 'bl-flow-ok': compatible(p) }" :title="portTitle(p, texts.input)">
      <Handle type="target" :id="'in:' + p.name" position="top" :connectable="blFlow.editable" />
      <span class="bl-flow-port-name">{{ p.name }}{{ p.many ? " …" : "" }}</span>
    </div>
  </div>`;

const OUT = `
  <div class="bl-flow-ports">
    <div v-for="p in data.outputs" :key="'out:' + p.name" class="bl-flow-port" :title="portTitle(p, texts.output)">
      <span class="bl-flow-port-name">{{ p.name }}</span>
      <Handle type="source" :id="'out:' + p.name" position="bottom" :connectable="blFlow.editable" />
    </div>
  </div>`;

const StepNode = {
  mixins: [nodeMixin],
  template: `<div class="bl-flow-node" :class="classes" :title="data.summary">${IN}${HEAD}${OUT}</div>`,
};

const BlockNode = {
  mixins: [nodeMixin],
  template: `<div class="bl-flow-node bl-flow-block" :class="classes" :title="data.summary">${IN}${HEAD}
    <div class="bl-flow-block-hint">{{ texts.block }}</div><div class="bl-flow-grow"></div>${OUT}</div>`,
};

const ChildNode = {
  mixins: [nodeMixin],
  template: `<div class="bl-flow-node bl-flow-child" :class="classes" :title="data.summary">
    <Handle type="target" position="left" :connectable="false" class="bl-flow-hidden" />
    ${HEAD}
    <Handle type="source" position="right" :connectable="false" class="bl-flow-hidden" />
  </div>`,
};

export default {
  components: { VueFlow, Controls, Background, StepNode, BlockNode, ChildNode },
  props: {
    graph: Object,
    editable: Boolean,
    selected: String,
    texts: Object,
    flowId: String,
  },
  setup(props) {
    const flow = useVueFlow(props.flowId);
    const shared = reactive({ dragging: null, editable: props.editable, texts: props.texts, selected: props.selected });
    return { flow, shared, MarkerType };
  },
  provide() {
    return { blFlow: this.shared };
  },
  data() {
    return { moved: {} };
  },
  computed: {
    nodes() {
      return (this.graph?.nodes || []).map((n) => (this.moved[n.id] ? { ...n, position: this.moved[n.id] } : n));
    },
    edges() {
      return (this.graph?.edges || []).map((e) => ({
        ...e,
        class: [e.class, e.data?.removable ? "bl-flow-removable" : ""].filter(Boolean).join(" "),
        markerEnd: MarkerType.ArrowClosed,
      }));
    },
  },
  watch: {
    selected(value) {
      this.shared.selected = value;
    },
    editable(value) {
      this.shared.editable = value;
    },
    texts(value) {
      this.shared.texts = value;
    },
  },
  methods: {
    outputType(nodeId, handle) {
      const node = (this.graph?.nodes || []).find((n) => n.id === nodeId);
      const port = node?.data.outputs.find((p) => "out:" + p.name === handle);
      return port?.type;
    },
    isValid(connection) {
      const target = (this.graph?.nodes || []).find((n) => n.id === connection.target);
      const port = target?.data.inputs.find((p) => "in:" + p.name === connection.targetHandle);
      const type = this.outputType(connection.source, connection.sourceHandle);
      return !!(this.editable && port && type && connection.source !== connection.target && port.accepts.includes(type));
    },
    onConnectStart(event) {
      if (event.handleType !== "source") return;
      this.shared.dragging = { nodeId: event.nodeId, type: this.outputType(event.nodeId, event.handleId) };
    },
    onConnectEnd() {
      this.shared.dragging = null;
    },
    onConnect(c) {
      this.$emit("connect", {
        source: c.source,
        output: portName(c.sourceHandle),
        target: c.target,
        input: portName(c.targetHandle),
      });
    },
    onNodeClick(event) {
      this.$emit("select", { id: event.node.id });
    },
    onEdgeClick(event) {
      const e = event.edge;
      if (!e.sourceHandle) return; // chain inside a CV block
      this.$emit("edge", {
        source: e.source,
        output: portName(e.sourceHandle),
        target: e.target,
        input: portName(e.targetHandle),
        removable: !!e.data?.removable,
      });
    },
    onDragStop(event) {
      for (const node of event.nodes || [event.node]) {
        this.moved[node.id] = { ...node.position };
      }
    },
    onDragOver(event) {
      if (!this.editable) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
    },
    onDrop(event) {
      const step = event.dataTransfer.getData("application/x-breathlab-step");
      if (!this.editable || !step) return;
      event.preventDefault();
      const point = this.flow.screenToFlowCoordinate({ x: event.clientX, y: event.clientY });
      const all = this.flow.getNodes.value ?? this.flow.getNodes;
      const block = all.find((n) => {
        if (n.type !== "block") return false;
        const { x, y } = n.computedPosition;
        const { width, height } = n.dimensions;
        return point.x >= x && point.x <= x + width && point.y >= y && point.y <= y + height;
      });
      this.$emit("drop", { step, block: block ? block.id : null });
    },
    fit() {
      this.flow.fitView({ padding: 0.1 });
    },
    resetLayout() {
      this.moved = {};
      this.$nextTick(() => this.fit());
    },
  },
  template: `
    <div class="bl-flow-wrap" @dragover="onDragOver" @drop="onDrop">
      <VueFlow
        :id="flowId"
        :nodes="nodes"
        :edges="edges"
        :nodes-connectable="editable"
        :edges-updatable="false"
        :delete-key-code="null"
        :is-valid-connection="isValid"
        :min-zoom="0.2"
        :max-zoom="2"
        fit-view-on-init
        @connect="onConnect"
        @connect-start="onConnectStart"
        @connect-end="onConnectEnd"
        @node-click="onNodeClick"
        @edge-click="onEdgeClick"
        @node-drag-stop="onDragStop"
      >
        <template #node-step="p"><StepNode v-bind="p" /></template>
        <template #node-block="p"><BlockNode v-bind="p" /></template>
        <template #node-child="p"><ChildNode v-bind="p" /></template>
        <Background :gap="20" pattern-color="var(--bl-line)" />
        <Controls :show-interactive="false" />
      </VueFlow>
    </div>`,
};
