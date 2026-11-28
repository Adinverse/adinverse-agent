package fw

// A tiny stand-in for the HTTP framework: it only records groups, middlewares and routes.

type Middleware struct{ Name string }

type Route struct {
	Method, Path string
	Handlers     []string
}

type Group struct {
	Prefix      string
	Middlewares []string
	Routes      []*Route
}

type App struct{ Groups []*Group }

func (a *App) Group(prefix string) *Group {
	g := &Group{Prefix: prefix}
	a.Groups = append(a.Groups, g)
	return g
}

func (g *Group) Use(mws ...Middleware) *Group {
	for _, m := range mws {
		g.Middlewares = append(g.Middlewares, m.Name)
	}
	return g
}

func (g *Group) add(method, path string, hs []any) {
	r := &Route{Method: method, Path: path}
	for _, h := range hs {
		if m, ok := h.(Middleware); ok {
			r.Handlers = append(r.Handlers, m.Name)
		} else {
			r.Handlers = append(r.Handlers, "handler")
		}
	}
	g.Routes = append(g.Routes, r)
}

func (g *Group) Get(path string, hs ...any)    { g.add("GET", path, hs) }
func (g *Group) Post(path string, hs ...any)   { g.add("POST", path, hs) }
func (g *Group) Delete(path string, hs ...any) { g.add("DELETE", path, hs) }
