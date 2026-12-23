// One ES module with Vue Flow; 'vue' stays external (NiceGUI's import map serves it).
import nodeResolve from "@rollup/plugin-node-resolve";
import replace from "@rollup/plugin-replace";
import terser from "@rollup/plugin-terser";

export default {
  input: "./src/index.mjs",
  external: ["vue"],
  output: {
    dir: "../../src/breathlab/ui/flow/lib/",
    format: "es",
    entryFileNames: "index.js",
    inlineDynamicImports: true,
  },
  plugins: [
    replace({ preventAssignment: true, "process.env.NODE_ENV": JSON.stringify("production") }),
    nodeResolve(),
    terser({ mangle: true }),
  ],
};
