from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.views import LoginView
from django.contrib.messages.views import SuccessMessageMixin
from django.shortcuts import redirect, render
from django.views.decorators.http import require_http_methods

from .models import Subscription


class SignInView(SuccessMessageMixin, LoginView):
    template_name = 'accounts/login.html'
    success_message = 'Welcome back.'


@require_http_methods(['GET', 'POST'])
def signup(request):
    form = UserCreationForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        form.save()
        messages.success(request, 'Account created. You can now log in.')
        return redirect('login')
    return render(request, 'accounts/signup.html', {'form': form})


@login_required
@require_http_methods(['GET', 'POST'])
def subscription(request):
    if request.method == 'POST':
        plan = request.POST.get('plan')
        if plan in Subscription.Plan.values:
            Subscription.objects.create(user=request.user, plan=plan)
            messages.success(request, f'Plan updated to {plan}.')
        else:
            messages.error(request, 'Unknown plan.')
        return redirect('subscription')
    return render(request, 'accounts/subscription.html', {
        'plans': Subscription.Plan.choices,
        'history': request.user.subscriptions.all(),
    })
