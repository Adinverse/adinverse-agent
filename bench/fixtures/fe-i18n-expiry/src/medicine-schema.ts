import { number, string } from './mini-yup.ts'
import { t } from './i18n.ts'

export const medicineSchema = {
  name: string().required(t('name_required')),
  price: number()
    .typeError('Price must be a number')
    .min(0, 'Price must be at least 0')
    .required(t('price_required')),
  stock: number().min(0, t('stock_min', { value: 0 })),
  expiryPeriod: string()
    .required('Please select when to receive expiry notifications')
    .oneOf(['1m', '3m', '6m'], 'Please select a valid notification period'),
  reorderLevel: number().min(0, 'Reorder level must be at least 0'),
}
