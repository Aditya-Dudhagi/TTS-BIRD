"""Creates and populates examples/enterprise.sqlite for benchmarks and demonstrations."""

import sqlite3
from pathlib import Path


def create_enterprise_database(db_path: Path):
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Create tables
    cur.execute("""
        CREATE TABLE users (
            user_id INTEGER PRIMARY KEY,
            email VARCHAR(255),
            full_name VARCHAR(120),
            account_status VARCHAR(50),
            created_at TIMESTAMP
        );
    """)
    cur.execute("""
        CREATE TABLE user_profiles (
            profile_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            phone_number VARCHAR(50),
            billing_address TEXT,
            country VARCHAR(100),
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
    """)
    cur.execute("""
        CREATE TABLE payment_methods (
            method_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            method_type VARCHAR(50),
            card_last4 CHAR(4),
            is_default BOOLEAN,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
    """)
    cur.execute("""
        CREATE TABLE user_payments (
            payment_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            payment_method_id INTEGER,
            amount_paid DECIMAL(12,2),
            currency VARCHAR(10),
            payment_status VARCHAR(50),
            transaction_date TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(user_id),
            FOREIGN KEY (payment_method_id) REFERENCES payment_methods(method_id)
        );
    """)
    cur.execute("""
        CREATE TABLE plans (
            plan_id INTEGER PRIMARY KEY,
            plan_name VARCHAR(100),
            monthly_price DECIMAL(10,2),
            seat_limit INTEGER
        );
    """)
    cur.execute("""
        CREATE TABLE user_subscriptions (
            subscription_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            plan_id INTEGER,
            subscription_status VARCHAR(50),
            start_date DATE,
            renewal_date DATE,
            FOREIGN KEY (user_id) REFERENCES users(user_id),
            FOREIGN KEY (plan_id) REFERENCES plans(plan_id)
        );
    """)
    cur.execute("""
        CREATE TABLE invoices (
            invoice_id INTEGER PRIMARY KEY,
            subscription_id INTEGER,
            total_invoiced_amount DECIMAL(12,2),
            paid_status VARCHAR(50),
            invoice_date DATE,
            FOREIGN KEY (subscription_id) REFERENCES user_subscriptions(subscription_id)
        );
    """)
    cur.execute("""
        CREATE TABLE categories (
            category_id INTEGER PRIMARY KEY,
            category_name VARCHAR(100),
            department VARCHAR(100)
        );
    """)
    cur.execute("""
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name VARCHAR(255),
            category_id INTEGER,
            sku VARCHAR(100),
            base_price DECIMAL(10,2),
            FOREIGN KEY (category_id) REFERENCES categories(category_id)
        );
    """)
    cur.execute("""
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            order_status VARCHAR(50),
            total_order_cost DECIMAL(12,2),
            placed_at TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
    """)
    cur.execute("""
        CREATE TABLE order_items (
            order_item_id INTEGER PRIMARY KEY,
            order_id INTEGER,
            product_id INTEGER,
            quantity INTEGER,
            unit_price DECIMAL(10,2),
            FOREIGN KEY (order_id) REFERENCES orders(order_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );
    """)
    cur.execute("""
        CREATE TABLE customer_churn_logs (
            churn_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            cancellation_reason TEXT,
            churn_date DATE,
            would_recommend BOOLEAN,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
    """)
    cur.execute("""
        CREATE TABLE support_agents (
            agent_id INTEGER PRIMARY KEY,
            agent_name VARCHAR(120),
            agent_email VARCHAR(255)
        );
    """)
    cur.execute("""
        CREATE TABLE support_tickets (
            ticket_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            agent_id INTEGER,
            ticket_priority VARCHAR(20),
            issue_summary VARCHAR(255),
            resolved_at TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(user_id),
            FOREIGN KEY (agent_id) REFERENCES support_agents(agent_id)
        );
    """)

    # Populate Sample Data
    cur.executemany(
        "INSERT INTO users VALUES (?, ?, ?, ?, ?);",
        [
            (1, "alice@enterprise.com", "Alice Smith", "active", "2023-01-15 08:30:00"),
            (2, "bob@techcorp.io", "Bob Johnson", "active", "2023-03-20 10:15:00"),
            (3, "charlie@finance.org", "Charlie Davis", "closed", "2022-11-05 14:00:00"),
            (4, "diana@globalretail.com", "Diana Prince", "active", "2023-05-12 11:45:00"),
        ],
    )

    cur.executemany(
        "INSERT INTO plans VALUES (?, ?, ?, ?);",
        [
            (10, "Starter", 49.00, 5),
            (20, "Professional", 199.00, 25),
            (30, "Enterprise", 999.00, 200),
        ],
    )

    cur.executemany(
        "INSERT INTO user_subscriptions VALUES (?, ?, ?, ?, ?, ?);",
        [
            (1001, 1, 30, "active", "2023-01-15", "2024-01-15"),
            (1002, 2, 20, "active", "2023-03-20", "2024-03-20"),
            (1003, 3, 30, "cancelled", "2022-11-05", "2023-11-05"),
            (1004, 4, 30, "active", "2023-05-12", "2024-05-12"),
        ],
    )

    cur.executemany(
        "INSERT INTO invoices VALUES (?, ?, ?, ?, ?);",
        [
            (5001, 1001, 11988.00, "paid", "2023-01-15"),
            (5002, 1002, 2388.00, "paid", "2023-03-20"),
            (5003, 1003, 11988.00, "paid", "2022-11-05"),
            (5004, 1004, 11988.00, "paid", "2023-05-12"),
        ],
    )

    cur.executemany(
        "INSERT INTO categories VALUES (?, ?, ?);",
        [
            (1, "Electronics", "Hardware"),
            (2, "Apparel", "Merchandise"),
        ],
    )

    cur.executemany(
        "INSERT INTO products VALUES (?, ?, ?, ?, ?);",
        [
            (201, "Wireless Conference Microphone", 1, "SKU-MIC-01", 149.99),
            (202, "4K Enterprise WebCam", 1, "SKU-CAM-02", 229.50),
            (203, "Company Branded Fleece Hoodie", 2, "SKU-APP-03", 65.00),
        ],
    )

    cur.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?);",
        [
            (701, 1, "fulfilled", 379.49, "2023-02-10 16:00:00"),
            (702, 2, "fulfilled", 65.00, "2023-04-01 09:30:00"),
            (703, 4, "fulfilled", 459.00, "2023-06-15 14:20:00"),
        ],
    )

    cur.executemany(
        "INSERT INTO order_items VALUES (?, ?, ?, ?, ?);",
        [
            (1, 701, 201, 1, 149.99),
            (2, 701, 202, 1, 229.50),
            (3, 702, 203, 1, 65.00),
            (4, 703, 202, 2, 229.50),
        ],
    )

    conn.commit()
    conn.close()
    print(f"Successfully generated SQLite benchmark database at: {db_path}")


if __name__ == "__main__":
    db_file = Path(__file__).parent / "enterprise.sqlite"
    create_enterprise_database(db_file)
