import { Component, inject, signal } from "@angular/core";
import { Auth, Dash, errText, User } from "./core";

type Account = User & { active: number };
@Component({
  standalone: true,
  template: ` <div class="d-pagehead">
      <h2>Account administration</h2>
      <button class="d-btn" (click)="audit()">Download audit log</button>
    </div>
    @if (error()) {
      <p role="alert" class="d-alert err">{{ error() }}</p>
    }
    <section class="d-panel">
      <div class="d-scroll">
        <table class="d-table">
          <thead>
            <tr>
              <th>Username</th>
              <th>Role</th>
              <th>Status</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            @for (u of users(); track u.id) {
              <tr>
                <td>{{ u.username }}</td>
                <td>{{ u.role }}</td>
                <td>{{ u.active ? "Active" : "Inactive" }}</td>
                <td>
                  @if (u.id !== auth.user()?.id) {
                    <button
                      class="d-btn sm"
                      (click)="update(u, { active: !u.active })"
                    >
                      {{ u.active ? "Deactivate" : "Activate" }}
                    </button>
                    <button
                      class="d-btn sm"
                      (click)="
                        update(u, {
                          role: u.role === 'user' ? 'admin' : 'user',
                        })
                      "
                    >
                      {{
                        u.role === "user" ? "Make admin" : "Remove admin role"
                      }}
                    </button>
                  } @else {
                    Your account
                  }
                </td>
              </tr>
            }
          </tbody>
        </table>
      </div>
    </section>`,
})
export class Admin {
  auth = inject(Auth);
  api = inject(Dash);
  users = signal<Account[]>([]);
  error = signal("");
  constructor() {
    this.load();
  }
  load() {
    this.api
      .get<{ users: Account[] }>("/admin/users")
      .subscribe({
        next: (r) => this.users.set(r.users),
        error: (e) => this.error.set(errText(e)),
      });
  }
  update(u: Account, body: object) {
    if (!confirm("Change account permissions for " + u.username + "?")) return;
    this.error.set("");
    this.api
      .patch("/admin/users/" + u.id, body)
      .subscribe({
        next: () => this.load(),
        error: (e) => this.error.set(errText(e)),
      });
  }
  audit() {
    this.api.download("/admin/audit.csv", "audit.csv", (s) =>
      this.error.set(s),
    );
  }
}
