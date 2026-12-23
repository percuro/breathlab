// Vue Flow's stylesheets next to the bundle (the Python element adds them to the page).
import { copyFileSync } from "node:fs";

const out = "../../src/breathlab/ui/flow/lib/";
copyFileSync("node_modules/@vue-flow/core/dist/style.css", out + "core.css");
copyFileSync("node_modules/@vue-flow/core/dist/theme-default.css", out + "theme.css");
copyFileSync("node_modules/@vue-flow/controls/dist/style.css", out + "controls.css");
