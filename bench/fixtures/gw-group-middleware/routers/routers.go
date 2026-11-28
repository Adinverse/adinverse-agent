package routers

import (
	"bench.local/gw/fw"
	"bench.local/gw/middlewares"
)

func Register(app *fw.App, h Handlers) {
	health := app.Group("/health")
	health.Get("/", h.List)

	public := app.Group("/public")
	public.Use(middlewares.RateLimit(10))
	public.Get("/clinics", h.List)

	cashier := app.Group("/cashier")
	cashier.Get("/items", middlewares.Auth("cashier:read"), h.List)
	cashier.Post("/items", middlewares.Auth("cashier:write"), h.Create)

	pharmacy := app.Group("/pharmacy")
	pharmacy.Get("/items", middlewares.Auth("pharmacy:read"), h.List)
	pharmacy.Post("/items", middlewares.Auth("pharmacy:write"), h.Create)

	lab := app.Group("/lab")
	lab.Get("/items", middlewares.Auth("lab:read"), h.List)
	lab.Post("/items", middlewares.Auth("lab:write"), h.Create)

	radiology := app.Group("/radiology")
	radiology.Get("/items", middlewares.Auth("radiology:read"), h.List)
	radiology.Post("/items", middlewares.Auth("radiology:write"), h.Create)

	billing := app.Group("/billing")
	billing.Get("/items", middlewares.Auth("billing:read"), h.List)
	billing.Post("/items", middlewares.Auth("billing:write"), h.Create)

	inventory := app.Group("/inventory")
	inventory.Get("/items", middlewares.Auth("inventory:read"), h.List)
	inventory.Post("/items", middlewares.Auth("inventory:write"), h.Create)

	reports := app.Group("/reports")
	reports.Get("/items", middlewares.Auth("reports:read"), h.List)
	reports.Post("/items", middlewares.Auth("reports:write"), h.Create)

	settings := app.Group("/settings")
	settings.Get("/items", middlewares.Auth("settings:read"), h.List)
	settings.Post("/items", middlewares.Auth("settings:write"), h.Create)
}
