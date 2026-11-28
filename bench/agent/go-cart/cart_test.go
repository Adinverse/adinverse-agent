package cart

import "testing"

func TestCount(t *testing.T) {
	c := &Cart{}
	c.Add("pen", 150, 2)
	c.Add("book", 1200, 1)
	if got := c.Count(); got != 3 {
		t.Fatalf("Count = %d, want 3", got)
	}
}

func TestTotal(t *testing.T) {
	c := &Cart{}
	c.Add("pen", 150, 2)
	c.Add("book", 1200, 1)
	c.Add("bag", 3000, 1)
	if got := c.Total(); got != 4500 {
		t.Fatalf("Total = %d, want 4500", got)
	}
}

func TestTotalEmpty(t *testing.T) {
	if got := (&Cart{}).Total(); got != 0 {
		t.Fatalf("Total = %d, want 0", got)
	}
}
