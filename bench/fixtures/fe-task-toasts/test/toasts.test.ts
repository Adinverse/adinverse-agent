import { test } from 'node:test'
import assert from 'node:assert/strict'
import { stockOpnameToasts } from '../src/stock-opname-toasts.ts'

const toasts = stockOpnameToasts(5)
test('saved', () => assert.equal(toasts.saved.message, 'stock_opname_saved'))
test('submitted', () => assert.equal(toasts.submitted.message, 'stock_opname_submitted:{"count":5}'))
test('failed', () => assert.equal(toasts.failed.message, 'stock_opname_save_failed'))
test('locked unchanged', () => assert.equal(toasts.locked.message, 'stock_opname_locked'))
test('variants unchanged', () => assert.deepEqual(Object.values(toasts).map((x) => x.variant),
  ['success', 'success', 'error', 'error']))
