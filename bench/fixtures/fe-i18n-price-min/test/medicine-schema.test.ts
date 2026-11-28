import { test } from 'node:test'
import assert from 'node:assert/strict'
import { medicineSchema as s } from '../src/medicine-schema.ts'

const msg = (field: { rules: { name: string; message: string }[] }, rule: string) =>
  field.rules.find((r) => r.name === rule)?.message

test('price min uses i18n', () => assert.equal(msg(s.price, 'min'), 'price_min:{"value":0}'))
test('price typeError unchanged', () => assert.equal(msg(s.price, 'typeError'), 'Price must be a number'))
test('expiry required uses i18n', () =>
  assert.equal(msg(s.expiryPeriod, 'required'), 'expiry_notification_period_required'))
test('expiry oneOf uses i18n', () => assert.equal(msg(s.expiryPeriod, 'oneOf'), 'expiry_notification_period_invalid'))
test('reorder level unchanged', () => assert.equal(msg(s.reorderLevel, 'min'), 'Reorder level must be at least 0'))
