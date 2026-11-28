package visits

type Item struct {
	Code string
	Qty  int
	Note string
}

type Visit struct {
	ID             string
	OrganizationID string
	VisitNumber    string
	Items          []Item
}

type Patient struct {
	ID             string
	OrganizationID string
	Name           string
}
