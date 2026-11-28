package routers

import (
	"testing"

	"bench.local/gw/fw"
)

func TestAuditOnGroups(t *testing.T) {
	app := &fw.App{}
	Register(app, Handlers{})
	audited := map[string]bool{"/cashier": true, "/pharmacy": true, "/lab": true, "/radiology": true,
		"/billing": true, "/inventory": true, "/reports": true, "/settings": true}
	for _, g := range app.Groups {
		g := g
		t.Run(g.Prefix, func(t *testing.T) {
			want := 0
			if audited[g.Prefix] {
				want = 1
			}
			if n := count(g.Middlewares, "audit"); n != want {
				t.Errorf("group %s: audit middleware %d times, want %d", g.Prefix, n, want)
			}
			for _, r := range g.Routes {
				if count(r.Handlers, "audit") != 0 {
					t.Errorf("route %s %s%s: audit must be on the group, not the route", r.Method, g.Prefix, r.Path)
				}
			}
		})
	}
}

func count(xs []string, s string) int {
	n := 0
	for _, x := range xs {
		if x == s {
			n++
		}
	}
	return n
}
