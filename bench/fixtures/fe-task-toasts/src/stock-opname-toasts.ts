import { t } from './i18n.ts'

type Toast = { variant: 'success' | 'error'; message: string }

export const stockOpnameToasts = (count: number): Record<string, Toast> => ({
  saved: { variant: 'success', message: 'Stock opname saved' },
  submitted: { variant: 'success', message: `Stock opname submitted (${count} items)` },
  failed: { variant: 'error', message: 'Failed to save stock opname' },
  locked: { variant: 'error', message: t('stock_opname_locked') },
})
