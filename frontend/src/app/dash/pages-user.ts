import { Component, inject } from "@angular/core";
import { FormsModule } from "@angular/forms";
import { Auth, Dash, Toasts, when, errText } from "./core";
@Component({
  selector: "d-profile",
  standalone: true,
  imports: [FormsModule],
  template: ` <div class="d-pagehead"><h2>Profile and Settings</h2></div>
    @if (auth.user(); as u) {
      <section class="d-panel">
        <h3>Account</h3>
        <dl class="d-dl">
          <dt>Username</dt>
          <dd>{{ u.username }}</dd>
          <dt>Email</dt>
          <dd>{{ u.email || "—" }}</dd>
          <dt>Role</dt>
          <dd>{{ u.role }}</dd>
          <dt>Created</dt>
          <dd>{{ when(u.created_at) }}</dd>
          <dt>Last sign-in</dt>
          <dd>{{ when(u.last_login) }}</dd>
        </dl>
      </section>
    }
    <section class="d-panel">
      <h3>Change password</h3>
      <form (ngSubmit)="change()" class="d-form">
        <label class="d-field"
          >Current password<input
            type="password"
            name="c"
            [(ngModel)]="current"
            autocomplete="current-password"
        /></label>
        <label class="d-field"
          >New password (10+ characters, letters and digits)<input
            type="password"
            name="n"
            [(ngModel)]="next"
            autocomplete="new-password"
        /></label>
        <button class="d-btn primary" type="submit">Update password</button>
      </form>
    </section>
    <section class="d-panel">
      <h3>Metric guide</h3>
      <dl class="d-dl">
        <dt>RMSE</dt>
        <dd>
          Root mean squared error, in the data's unit. Lower is better; large
          misses count more.
        </dd>
        <dt>MAE</dt>
        <dd>Average absolute miss, in the data's unit. Lower is better.</dd>
        <dt>MSE</dt>
        <dd>
          Mean squared error (RMSE²). Lower is better; the unit is squared.
        </dd>
        <dt>R²</dt>
        <dd>
          Share of variation explained relative to predicting the test-period
          average. 1 is perfect; below 0 means worse than that simple guess.
        </dd>
        <dt>WAPE</dt>
        <dd>
          Sum of absolute errors divided by total absolute observed use, shown
          as a percentage.
        </dd>
        <dt>Bias</dt>
        <dd>
          Average observed use minus forecast. Positive values indicate
          underprediction.
        </dd>
      </dl>
    </section>`,
})
export class Profile {
  auth = inject(Auth);
  private api = inject(Dash);
  private toast = inject(Toasts);
  current = "";
  next = "";
  when = when;
  change() {
    this.api
      .post("/auth/change-password", {
        current_password: this.current,
        new_password: this.next,
      })
      .subscribe({
        next: () => {
          this.toast.show("Password updated.");
          this.current = this.next = "";
        },
        error: (e) => this.toast.show(errText(e), "err"),
      });
  }
}
