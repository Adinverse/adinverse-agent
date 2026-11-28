import { readFileSync } from "node:fs";

const messages = JSON.parse(
  readFileSync(new URL("../locales/en.json", import.meta.url), "utf8"),
);

export function t(key, params = {}) {
  const template = messages[key];
  if (template === undefined) throw new Error(`missing message: ${key}`);
  return template.replace(/\{(\w+)\}/g, (_, k) => String(params[k]));
}
