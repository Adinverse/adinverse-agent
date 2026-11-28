package middlewares

import "bench.local/gw/fw"

func AuditLog() fw.Middleware        { return fw.Middleware{Name: "audit"} }
func Auth(perm string) fw.Middleware { return fw.Middleware{Name: "auth:" + perm} }
func RateLimit(n int) fw.Middleware  { return fw.Middleware{Name: "ratelimit"} }
