import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { welcome, goodbye, emptyCart } from "./src/banner.js";

test("welcome", () => assert.equal(welcome("Ada"), "Hello, Ada!"));
test("goodbye", () => assert.equal(goodbye("Ada"), "Goodbye, Ada."));
test("emptyCart text is unchanged", () => assert.equal(emptyCart(), "Your cart is empty"));
