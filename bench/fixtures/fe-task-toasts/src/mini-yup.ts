export type Rule = { name: string; arg?: unknown; message: string }

// A tiny stand-in for yup: it only records rules and their messages.
export class Field {
  rules: Rule[] = []
  private add(name: string, message: string, arg?: unknown) {
    this.rules.push({ name, arg, message })
    return this
  }
  typeError(message: string) { return this.add('typeError', message) }
  min(n: number, message: string) { return this.add('min', message, n) }
  required(message: string) { return this.add('required', message) }
  oneOf(values: unknown[], message: string) { return this.add('oneOf', message, values) }
}

export const number = () => new Field()
export const string = () => new Field()
