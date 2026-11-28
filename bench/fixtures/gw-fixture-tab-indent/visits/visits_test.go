package visits

import "testing"

func TestVisitFixture(t *testing.T) {
	if visitFixture.VisitNumber != "BL-261110-0001" {
		t.Errorf("visitFixture.VisitNumber = %q, want BL-261110-0001", visitFixture.VisitNumber)
	}
	if visitFixture.Items[0].Note != "urgent" {
		t.Errorf("item A1 Note = %q, want urgent", visitFixture.Items[0].Note)
	}
	if visitFixture.Items[1].Note != "" {
		t.Errorf("item B2 Note = %q, want empty", visitFixture.Items[1].Note)
	}
	if patientFixture.Name != "Sari" {
		t.Errorf("patient fixture changed")
	}
}
