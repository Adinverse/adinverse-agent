import { t } from "./i18n.js";

export function welcome(name) {
  return t("greeting", { name });
}

export function goodbye(name) {
  return t("farewell", { name });
}

export function emptyCart() {
  return "Your cart is empty";
}
