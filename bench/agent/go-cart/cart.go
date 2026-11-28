package cart

// Item is one line in a cart.
type Item struct {
	Name  string
	Price int // cents
	Qty   int
}

// Cart holds the items a customer wants to buy.
type Cart struct {
	Items []Item
}

// Add appends an item to the cart.
func (c *Cart) Add(name string, price, qty int) {
	c.Items = append(c.Items, Item{Name: name, Price: price, Qty: qty})
}

// Count returns how many units are in the cart.
func (c *Cart) Count() int {
	n := 0
	for _, it := range c.Items {
		n += it.Qty
	}
	return n
}

// Total returns the sum of price*qty over all items, in cents.
func (c *Cart) Total() int {
	sum := 0
	for i := 0; i < len(c.Items)-1; i++ {
		sum += c.Items[i].Price * c.Items[i].Qty
	}
	return sum
}
