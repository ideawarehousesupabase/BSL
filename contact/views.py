from django.contrib import messages
from django.shortcuts import redirect, render
from django.views.decorators.http import require_http_methods

from .forms import ContactForm


@require_http_methods(['GET', 'POST'])
def contact(request):
    form = ContactForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        message = form.save(commit=False)
        if request.user.is_authenticated:
            message.user = request.user
        message.save()
        messages.success(request, "Thanks! We'll get back to you.")
        return redirect('contact')
    return render(request, 'contact/contact.html', {'form': form})
