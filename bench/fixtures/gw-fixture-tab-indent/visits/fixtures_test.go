package visits

var visitFixture = Visit{
	ID:             "v-1",
	OrganizationID: "org-1",
	Items: []Item{
		{
			Code: "A1",
			Qty:  1,
		},
		{
			Code: "B2",
			Qty:  3,
		},
	},
}

var patientFixture = Patient{
	ID:             "p-1",
	OrganizationID: "org-1",
	Name:           "Sari",
}
