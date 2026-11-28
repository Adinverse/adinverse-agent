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
	cashier.Use(middlewares.AuditLog())
	cashier.Get("/items", middlewares.Auth("cashier:read"), h.List)
	cashier.Post("/items", middlewares.AuditLog(), middlewares.Auth("cashier:write"), h.Create)

	pharmacy := app.Group("/pharmacy")
	pharmacy.Use(middlewares.AuditLog())
	pharmacy.Get("/items", middlewares.Auth("pharmacy:read"), h.List)
	pharmacy.Post("/items", middlewares.AuditLog(), middlewares.Auth("pharmacy:write"), h.Create)

	lab := app.Group("/lab")
	lab.Use(middlewares.AuditLog())
	lab.Get("/items", middlewares.Auth("lab:read"), h.List)
	lab.Post("/items", middlewares.AuditLog(), middlewares.Auth("lab:write"), h.Create)

	radiology := app.Group("/radiology")
	radiology.Use(middlewares.AuditLog())
	radiology.Get("/items", middlewares.Auth("radiology:read"), h.List)
	radiology.Post("/items", middlewares.AuditLog(), middlewares.Auth("radiology:write"), h.Create)

	billing := app.Group("/billing")
	billing.Use(middlewares.AuditLog())
	billing.Get("/items", middlewares.Auth("billing:read"), h.List)
	billing.Post("/items", middlewares.AuditLog(), middlewares.Auth("billing:write"), h.Create)

	inventory := app.Group("/inventory")
	inventory.Use(middlewares.AuditLog())
	inventory.Get("/items", middlewares.Auth("inventory:read"), h.List)
	inventory.Post("/items", middlewares.AuditLog(), middlewares.Auth("inventory:write"), h.Create)

	reports := app.Group("/reports")
	reports.Use(middlewares.AuditLog())
	reports.Get("/items", middlewares.Auth("reports:read"), h.List)
	reports.Post("/items", middlewares.AuditLog(), middlewares.Auth("reports:write"), h.Create)

	settings := app.Group("/settings")
	settings.Use(middlewares.AuditLog())
	settings.Get("/items", middlewares.Auth("settings:read"), h.List)
	settings.Post("/items", middlewares.Auth("settings:write"), h.Create)
}
